# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pre-KV warmup covers prefill and the DP-unified decode head."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs
from conftest import require_gpu_stack

require_gpu_stack("aiter")


@pytest.fixture
def runner_module():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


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
        speculative_config=None,
    )
    runner.block_size = 16
    runner.label = "test"
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None)
    runner.warmup_max_tokens = lambda: warmup_tokens
    seen = []
    runner.forward = seen.append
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
        speculative_config=(
            SimpleNamespace(use_dspark=lambda: True, num_speculative_tokens=width - 1)
            if width > 1
            else None
        ),
    )
    runner.block_size, runner.label = 16, "test"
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
    runner_module,
    monkeypatch,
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
def test_mla_dcp_decode_warmup_without_a_kv_pool(dummy, rank, width):
    """DP2/TP2/DCP2 reaches this host staging before the attention bypass."""
    with atom_under_stubs() as load:
        mla = load("atom.model_ops.attentions.aiter_mla")
        from atom.utils import CpuGpuBuffer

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
            name: CpuGpuBuffer(
                *shape, dtype=torch.int32, device="cpu", pin_memory=False
            )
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
        builder.is_sparse = builder._publishes_dcp_local_lens = builder._indexer_fp4 = (
            False
        )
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
