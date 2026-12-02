# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pre-KV warmup covers prefill and the DP-unified decode head."""

from types import SimpleNamespace

import pytest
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
    "width,tokens,dpa_rows,plain_dp_rows", [(1, 16, 4, 4), (8, 16, 2, 1), (8, 7, 0, 0)]
)
def test_dp_decode_warmup_independent_of_mixed(
    runner_module,
    monkeypatch,
    mixed,
    dp_attention,
    dp_size,
    width,
    tokens,
    dpa_rows,
    plain_dp_rows,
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
    runner.tokenID_processor = SimpleNamespace(clean=lambda: events.append("clean"))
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
    rows = (dpa_rows if dp_attention else plain_dp_rows) if dp_size > 1 else 0
    assert len(seen) == 1 + int(rows > 0)
    # Keep the prefill peak when decode executes: no intervening reset.
    assert events == ["reset"] + ["forward", "clean"] * len(seen)
    if rows:
        batch = seen[-1]
        assert not batch.has_prefill and batch.is_dummy_run
        assert batch.total_seqs_num_decode == rows
        assert batch.total_tokens_num == rows * width <= runner.warmup_max_tokens()
        assert batch.num_spec_step == width - 1
        assert batch.num_scheduled_tokens.tolist() == [width] * rows
        assert batch.context_lens.tolist() == [width + 1] * rows
        if width > 1:
            assert batch.scheduled_spec_decode_tokens.shape == (rows, width - 1)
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
