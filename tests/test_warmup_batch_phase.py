# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pre-KV warmup covers prefill and the DP-unified decode head."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def runner_module(load):
    return load("atom.model_engine.model_runner")


@pytest.mark.parametrize("max_model_len,warmup_tokens", [(4096, 16384), (8192, 4096)])
def test_warmup_batch_is_a_prefill(
    runner_module, monkeypatch, max_model_len, warmup_tokens
):
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=max_model_len,
        max_num_seqs=256,
        max_num_batched_tokens=warmup_tokens,
        enable_dp_attention=True,
        enable_tbo_decode=False,
        parallel_config=SimpleNamespace(data_parallel_size=2),
        pipeline_parallel_size=1,
        speculative_config=None,
        enable_dwdp=False,
    )
    runner.block_size = 16
    runner.label = "test"
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None, is_pd_producer=False)
    runner.warmup_max_tokens = lambda: warmup_tokens
    runner.model = torch.nn.Module()
    events = []
    runner.model.warmup_prefill_kernels = lambda n: events.append(n) or True
    monkeypatch.setattr(runner_module, "_forward_cpu_groups", lambda: ("tp", "pcp"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: events.append(group)
    )
    seen = []

    def forward(batch):
        assert events == [warmup_tokens, "sync", "tp", "pcp"]
        seen.append(batch)

    runner.forward = forward
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=2)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )

    runner.warmup_model()

    batch, decode = seen
    assert batch.has_prefill
    assert batch.total_tokens_num == sum(batch.num_scheduled_tokens)
    # The rows the KV budget scales the prefill graphs' pool from.
    assert runner.warmup_tokens == batch.total_tokens_num
    assert not decode.has_prefill
    assert decode.total_seqs_num_decode == 256


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("dp_attention", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize(
    "width,tokens,producer,expected_rows",
    [
        (1, 16, False, 4),
        (1, 4, False, 4),
        (8, 16, False, 2),
        (8, 7, False, 0),
        (8, 7, True, 4),
    ],
)
def test_dp_decode_warmup_independent_of_mixed(
    runner_module,
    monkeypatch,
    mixed,
    dp_attention,
    dp_size,
    width,
    tokens,
    producer,
    expected_rows,
):
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=128,
        max_num_seqs=4,
        enable_dp_attention=dp_attention,
        enable_mixed_prefill_decode=mixed,
        max_num_batched_tokens=tokens,
        prefill_context_parallel_size=1,
        enable_tbo_decode=False,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        pipeline_parallel_size=1,
        speculative_config=(
            SimpleNamespace(use_dspark=lambda: True, num_speculative_tokens=width - 1)
            if width > 1
            else None
        ),
        enable_dwdp=False,
    )
    runner.block_size, runner.label = 16, "test"
    runner.model = torch.nn.Module()
    seen, events = [], []
    runner.tokenID_processor = SimpleNamespace(
        clean=lambda: events.append("clean"), is_pd_producer=producer
    )
    runner.forward = lambda batch: (seen.append(batch), events.append("forward"))
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=dp_size)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda,
        "reset_peak_memory_stats",
        lambda: events.append("reset"),
    )
    runner.warmup_model()
    rows = expected_rows if dp_size > 1 else 0
    assert len(seen) == 1 + int(rows > 0)
    # Keep the prefill peak when decode executes: no intervening reset.
    assert events == ["reset"] + ["forward", "clean"] * len(seen)
    if rows:
        scheduled_width = 1 if producer else width
        batch = seen[-1]
        assert not batch.has_prefill and batch.is_dummy_run
        assert batch.total_seqs_num_decode == rows
        assert batch.total_tokens_num == rows * scheduled_width <= tokens
        assert batch.num_spec_step == scheduled_width - 1
        assert batch.num_scheduled_tokens.tolist() == [scheduled_width] * rows
        assert batch.context_lens.tolist() == [scheduled_width + 1] * rows
        if scheduled_width > 1:
            assert batch.scheduled_spec_decode_tokens.shape == (
                rows,
                scheduled_width - 1,
            )
        else:
            assert batch.scheduled_spec_decode_tokens is None


@pytest.mark.parametrize(
    "bound, mtp_k, expected",
    [
        # Uncalibrated / unbounded: the maximum decode already runs sharded.
        (None, 0, [(64, 1)]),
        # Measured 0: the sharded head never runs; nothing more to warm.
        (0, 0, [(64, 1)]),
        # allgather-like bound 16: the maximum (64 tokens) runs replicated, so
        # the largest sharded decode, 16 x 1, is warmed as well.
        (16, 0, [(64, 1), (16, 1)]),
        # MTP3 (width 4): 64 x 4 replicated, 4 x 4 = 16 tokens sharded.
        (16, 3, [(64, 4), (4, 4)]),
        # The maximum is within the bound: it is the sharded head's peak.
        (256, 3, [(64, 4)]),
    ],
)
def test_default_warmup_runs_the_sharded_head_at_its_bound(
    runner_module, load, monkeypatch, bound, mtp_k, expected
):
    """Mixed off, KV is sized from `warmup_model`'s peak alone. When the
    largest decode is above the DP-sharded head's token bound it takes the
    replicated head, so warmup also runs the largest decode the sharded head
    still takes: its exchange buffers then count before KV sizing."""
    eh = load("atom.model_ops.embed_head")
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.dp_head_max_tokens = bound
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=128,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        enable_dp_attention=True,
        enable_mixed_prefill_decode=False,
        enable_tbo_decode=False,
        prefill_context_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=8),
        enable_dwdp=False,
        pipeline_parallel_size=1,
        speculative_config=(
            SimpleNamespace(use_dspark=lambda: False, num_speculative_tokens=mtp_k)
            if mtp_k
            else None
        ),
    )
    if mtp_k:
        runner.drafter = SimpleNamespace(mtp_k=mtp_k, is_block_drafter=False)
    runner.block_size, runner.label = 16, "test"
    runner.model = torch.nn.Sequential(torch.nn.Linear(2, 2), head)
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None, is_pd_producer=False)
    seen = []
    runner.forward = seen.append
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=8)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )
    runner.warmup_model()
    prefill, *decodes = seen
    assert prefill.has_prefill
    assert [
        (b.total_seqs_num_decode, b.total_tokens_num // b.total_seqs_num_decode)
        for b in decodes
    ] == expected
    for b in decodes:
        assert not b.has_prefill and b.is_dummy_run
    # The extra decode is the sharded head's: within its token bound.
    for b in decodes[1:]:
        assert b.total_tokens_num <= bound < decodes[0].total_tokens_num


@pytest.mark.parametrize("tbo_decode", [False, True])
@pytest.mark.parametrize("bound", [9, 16])
def test_the_at_bound_probe_takes_the_sharded_head_as_prepare_model_settles_it(
    runner_module, load, monkeypatch, tbo_decode, bound
):
    """The at-bound probe must run the sharded head after `prepare_model`
    settles its shape (`ForwardMode.decide`, before graph capture: ladder
    [0]). Decode TBO pads an odd off-ladder count up by one, so 9 requests
    would run 10 tokens, above a bound of 9, on the replicated head; the probe
    is the largest even count instead."""
    eh = load("atom.model_ops.embed_head")
    from atom.utils.region_graph import TokenGraph

    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.dp_shards_vocab, head.dp_head_max_tokens = True, bound
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=128,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        enable_dp_attention=True,
        enable_mixed_prefill_decode=False,
        enable_tbo_decode=tbo_decode,
        prefill_context_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=8),
        enable_dwdp=False,
        pipeline_parallel_size=1,
        speculative_config=None,
    )
    runner.block_size, runner.label = 16, "test"
    runner.model = torch.nn.Sequential(head)
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None, is_pd_producer=False)
    seen = []
    runner.forward = seen.append
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=8)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )
    runner.warmup_model()
    _, max_decode, *probe = seen
    expected = bound - bound % 2 if tbo_decode else bound
    assert [b.total_seqs_num_decode for b in probe] == [expected]

    monkeypatch.setattr(
        TokenGraph, "captured_sizes", staticmethod(lambda phase=None: ())
    )
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=object()),
    )

    def sharded(batch):
        mode = runner_module.ForwardMode.decide(
            batch=batch,
            dp_size=1,
            dp_group=None,
            enforce_eager=True,
            step_needs_eager=False,
            capture_sizes=np.asarray([0], dtype=np.int32),
            is_block_drafter=False,
            tbo_on=False,
            local_tbo=(False, False, 0, 0),
            max_seqlen_q=1,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
            tbo_decode=tbo_decode,
        )
        return head._can_use_dp_sharded_head(mode)

    assert not sharded(max_decode)
    assert sharded(probe[0])


def test_a_stage_without_the_head_runs_the_last_stages_bound_probe(
    runner_module, load, monkeypatch
):
    """Under PP only the last stage holds the head, but the stages pass
    activations on, so every stage must run the same warmup forwards. A stage
    without the head takes the last stage's bound from a MAX over the PP
    group and runs the at-bound probe too."""
    mixed_profile = load("atom.model_engine.mixed_profile")
    reduced = []

    def pp_max(t, op=None, group=None):
        reduced.append((group, op))
        t.copy_(torch.maximum(t, torch.tensor([16])))

    monkeypatch.setattr(
        mixed_profile, "_pp_group", lambda: SimpleNamespace(device_group="pp")
    )
    monkeypatch.setattr(mixed_profile.torch.distributed, "all_reduce", pp_max)
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=128,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        enable_dp_attention=True,
        enable_mixed_prefill_decode=False,
        enable_tbo_decode=False,
        prefill_context_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=8),
        enable_dwdp=False,
        pipeline_parallel_size=2,
        speculative_config=None,
    )
    runner.block_size, runner.label, runner.device = 16, "stage0", "cpu"
    runner.model = torch.nn.Sequential(torch.nn.Linear(2, 2))  # no lm_head here
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None, is_pd_producer=False)
    seen = []
    runner.forward = seen.append
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=8)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )
    runner.warmup_model()
    assert [b.total_tokens_num for b in seen[1:]] == [64, 16]
    assert reduced == [("pp", torch.distributed.ReduceOp.MAX)]


def test_every_stage_warms_up_on_the_rows_the_last_stage_does(
    runner_module, monkeypatch
):
    """A block drafter warms up on >= 2 sequences. Read off the drafter, a
    stage without one sent 1 x 5000 rows to a last stage expecting 2 x 4096."""
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    rows = []
    for drafter in (None, SimpleNamespace(is_block_drafter=True)):
        runner = object.__new__(runner_module.ModelRunner)
        runner.config = SimpleNamespace(
            max_model_len=5000,
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            enable_dp_attention=False,
            prefill_context_parallel_size=1,
            speculative_config=SimpleNamespace(use_dspark=lambda: True),
            enable_dwdp=False,
            parallel_config=SimpleNamespace(data_parallel_size=1),
        )
        if drafter is not None:
            runner.drafter = drafter
        runner.block_size, runner.label = 16, "stage"
        runner.tokenID_processor = SimpleNamespace(clean=lambda: None)
        runner.forward = lambda batch: rows.append(
            (batch.total_seqs_num, batch.total_tokens_num)
        )
        runner.warmup_model()
    assert rows == [(2, 8192), (2, 8192)]


def test_a_block_drafter_warms_up_on_no_more_sequences_than_a_step_holds(
    runner_module, monkeypatch
):
    """``--max-num-seqs 1``: the step's buffers hold one sequence, so the
    block drafter's two-sequence warmup floor stops at one (a deployment that
    never batches two requests never needs the batch dim dynamic); two wrote
    past the sampling buffers and failed every rank's warmup."""
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    runner = object.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=1 << 20,
        max_num_seqs=1,
        max_num_batched_tokens=16384,
        enable_dp_attention=False,
        prefill_context_parallel_size=1,
        speculative_config=SimpleNamespace(use_dspark=lambda: True),
        enable_dwdp=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    runner.drafter = SimpleNamespace(is_block_drafter=True)
    runner.block_size, runner.label = 16, "stage"
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None)
    rows = []
    runner.forward = lambda batch: rows.append(batch.total_seqs_num)
    runner.warmup_model()
    assert rows == [1]


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("width", [1, 8])
def test_mla_dcp_decode_warmup_without_a_kv_pool(load, dummy, rank, width):
    """DP2/TP2/DCP2 reaches this host staging before the attention bypass."""
    from atom.utils import CpuGpuBuffer

    mla = load("atom.model_ops.attentions.aiter_mla")
    running_bs, rows = 3, 2
    tokens = running_bs * width
    shapes = {
        "slot_mapping": (tokens,),
        "positions": (tokens,),
        "context_lens": (running_bs,),
        "kv_last_page_lens": (running_bs,),
        "cu_seqlens_q": (running_bs + 1,),
        "kv_indptr": (running_bs + 1,),
        "g_kv_indptr": (running_bs + 1,),
        "kv_indices": (tokens,),
        "block_tables": (running_bs, 2),
    }
    var = {
        name: CpuGpuBuffer(*shape, dtype=torch.int32, device="cpu", pin_memory=False)
        for name, shape in shapes.items()
    }
    var["cu_seqlens_q"].np[:] = [0, width, 2 * width, 3 * width]
    var["slot_mapping"].np[:] = 99
    builder = object.__new__(mla.AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars=var,
        block_size=16,
        config=SimpleNamespace(max_model_len=32),
        tokenID_processor=SimpleNamespace(verify_ctx_lens=lambda ctx: ctx),
    )
    builder.block_size, builder.dcp_world_size, builder.dcp_rank = 16, 2, rank
    builder.cp_kv_cache_interleave_size = 1
    builder.is_sparse = builder._publishes_dcp_local_lens = builder._indexer_fp4 = False
    builder.index_kpool, builder.dtype_q = 1, torch.bfloat16
    batch = SimpleNamespace(
        total_seqs_num_decode=rows,
        total_seqs_num_prefill=0,
        total_tokens_num_decode=rows * width,
        context_lens=np.full(rows, width + 1, dtype=np.int32),
        num_scheduled_tokens=np.full(rows, width, dtype=np.int32),
        block_tables=[] if dummy else [[2], [3]],
        is_dummy_run=dummy,
    )
    counts = {}
    group = SimpleNamespace(
        set_counts=counts.update,
        set_count=lambda *a: None,
        after_publish=lambda callback: None,
    )
    metadata, _ = builder.stage_decode(batch, running_bs, tokens, width, group)
    positions = list(range(1, width + 1)) * rows
    expected = (
        [-1] * (rows * width)
        if dummy
        else [
            page * 16 + pos // 2 if pos % 2 == rank else -1
            for page in (2, 3)
            for pos in range(1, width + 1)
        ]
    )
    assert var["slot_mapping"].np.tolist() == expected + [-1] * width
    assert var["positions"].np.tolist() == positions + [0] * width
    assert var["g_kv_indptr"].np.tolist() == [
        0,
        width + 1,
        2 * (width + 1),
        2 * (width + 1),
    ]
    assert metadata.max_seqlen_q == width
    assert counts["positions"] == counts["slot_mapping"] == tokens


@pytest.mark.parametrize("qwen4_exp", [False, True])
@pytest.mark.parametrize(
    "dummy,replayssm", [(True, False), (True, True), (False, False)]
)
def test_gdn_decode_before_state_allocation(
    load, monkeypatch, qwen4_exp, dummy, replayssm
):
    """Dummy decode bypasses state; an empty live DP-sync batch still builds it."""
    gdn = load("atom.model_ops.attentions.gdn_attn")

    builder_type = gdn.GDNAttentionMetadataBuilder
    if qwen4_exp:
        from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpMetadataBuilder

        builder_type = Qwen4ExpMetadataBuilder
    builder = object.__new__(builder_type)
    builder.block_size = 16
    builder._dense_decode_metadata_read = builder._has_sparse_attention = False
    builder.use_spec_decode = builder._has_state_fork = False
    builder.replayssm = replayssm
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(max_model_len=16), forward_vars={}
    )
    # Host staging buffers exist before the per-request state pool does.
    for name in ("non_spec_state_indices", "non_spec_state_indices_in"):
        builder.model_runner.forward_vars[name] = SimpleNamespace(
            gpu=torch.full((2,), -1)
        )
    builder.non_spec_query_start_loc = torch.zeros(3, dtype=torch.int32)
    extensions = []

    def finish_extension(*args, **kwargs):
        extensions.append(True)
        return object()

    builder._finish_qsa = builder._finish_ple = finish_extension
    rows = 2 if dummy else 0
    batch = SimpleNamespace(
        is_dummy_run=dummy,
        block_tables=[],
        total_seqs_num_decode=rows,
        total_tokens_num_decode=rows,
        total_seqs_num_prefill=0,
        total_tokens_num_prefill=0,
        total_seqs_num=rows,
        total_tokens_num=rows,
    )
    metadata = SimpleNamespace(
        max_seqlen_k=2,
        cu_seqlens_q=torch.tensor([0, 1, 2] if dummy else [0, 0, 0]),
    )
    builder.finish_decode(batch, metadata, 2, 2, 1)
    if not dummy:
        assert metadata.gdn_metadata is not None
        assert metadata.gdn_metadata.num_actual_tokens == 0
        assert len(extensions) == (2 if qwen4_exp else 0)
        return

    # Call the real layer entry points with no serving KV/state allocated.
    context = SimpleNamespace(attn_metadata=metadata, kv_cache_data=None)
    layer = SimpleNamespace(layer_num=0)
    from atom.model_ops import attention_gdn as gdn_layer

    monkeypatch.setattr(gdn_layer, "get_forward_context", lambda: context)
    out = torch.full((2, 4), float("nan"), dtype=torch.bfloat16)
    result = gdn_layer.GatedDeltaNet.forward(layer, None, None, None, out, "layer_0")
    assert result is out and not out.count_nonzero()
    from atom.models.kimi_k3 import model as kda

    monkeypatch.setattr(kda, "get_forward_context", lambda: context)
    result = kda.KimiKDAAttention._forward_impl(layer, torch.ones_like(out))
    torch.testing.assert_close(result, out)
    assert metadata.gdn_metadata is None
    if qwen4_exp:
        assert metadata.qsa_metadata is None
        assert metadata.ple_metadata is None
        assert not extensions


def test_warmup_agrees_on_a_mega_moe_timeout_after_the_dummy_forward(
    runner_module, monkeypatch
):
    # The startup dummy forward is MegaMoE's first big-M launch: a wait it
    # timed out on is agreed and reset right after it, not at the first request.
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=4096,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        enable_dp_attention=False,
        speculative_config=None,
        enable_dwdp=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    runner.block_size = 16
    runner.label = "test"
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None)
    runner.warmup_max_tokens = lambda: 4096
    order = []
    runner.forward = lambda batch: order.append("forward")
    runner.sp_mega_moe = SimpleNamespace(
        after_warmup=lambda *stage: order.append(("after_warmup", stage))
    )
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        runner_module.torch.cuda, "reset_peak_memory_stats", lambda: None
    )

    runner.warmup_model()

    assert order == ["forward", ("after_warmup", ())]


def test_capture_agrees_on_a_mega_moe_timeout_after_its_warmup_runs(runner_module):
    # Capture's warmup runs call the model outside before_step; a MegaMoE wait
    # they timed out on is agreed and reset once capture is done.
    import inspect

    src = inspect.getsource(runner_module.ModelRunner.capture_cudagraph)
    tail = src[src.index("_record_prefill_graphs") :]
    assert 'after_warmup("CUDA-graph capture warmups")' in tail
