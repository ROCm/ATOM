# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Token logprobs scored on a GPU match the CPU reference, and the row plan
stages without a pageable H2D copy or readback."""

from types import SimpleNamespace
from unittest.mock import ANY, patch

import numpy as np
import pytest
import torch

from atom.model_engine.token_logprobs import (
    _logprob_rows,
    capture_token_logits,
    gather_token_logprobs,
)


def test_gpu_ragged_probabilities_match_cpu_reference():
    logits = torch.arange(6 * 257, dtype=torch.float32).reshape(6, 257).sin()
    ids = torch.tensor([[1, 2, -1, -1], [5, 6, -1, -1]])
    batch = SimpleNamespace(return_logprobs=[True, True], top_logprobs=[20, 20])

    def metadata(device):
        return SimpleNamespace(
            num_draft_tokens_np=np.array([3, 1]),
            cu_num_draft_tokens=torch.tensor([3, 4], device=device),
            target_logits_indices=torch.tensor([0, 1, 2, 4], device=device),
            bonus_logits_indices=torch.tensor([3, 5], device=device),
        )

    logits = logits.unsqueeze(1)
    expected = gather_token_logprobs(logits, ids, batch, metadata("cpu"))
    actual = gather_token_logprobs(logits.cuda(), ids.cuda(), batch, metadata("cuda"))
    for reference, result in zip(expected, actual):
        torch.testing.assert_close(result.cpu(), reference, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bs", [32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [0, 5])
def test_decode_all_logprobs_reuses_gpu_logits(bs, dtype, k):
    from atom.model_engine import token_logprobs
    from atom.model_engine.model_runner import ModelRunner
    from atom.utils import CpuGpuBuffer

    batch = SimpleNamespace(
        total_seqs_num=bs,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=bs,
        temperatures=np.ones(bs, np.float32),
        top_ks=np.full(bs, -1, np.int32),
        top_ps=np.ones(bs, np.float32),
        required_channel=None,
        return_logprobs=[True] * bs,
        any_logprobs=True,
        logprob_requested=tuple(range(bs)),
        top_logprobs=[k] * bs,
    )
    # Center before casting so values in each row stay distinct even in BF16.
    raw = torch.arange(bs * 257).view(bs, 1, 257).remainder(263) - 131
    logits = (raw.float() / 32).to(dtype)
    ids = torch.arange(bs, dtype=torch.int32)
    reference = logits.double().log_softmax(-1)
    sampled = reference.gather(-1, ids.long().view(bs, 1, 1))
    top, top_ids = reference.topk(k)
    ranks = (reference > sampled).sum(-1).int() + 1

    runner = object.__new__(ModelRunner)
    runner.verify_head = None
    runner.forward_vars = {
        "temperatures": CpuGpuBuffer(bs, dtype=torch.float32, device="cuda"),
        "logprob_request_indices": CpuGpuBuffer(
            3 * bs, dtype=torch.int64, device="cuda"
        ),
    }
    counts = {}
    runner.prepare_sample(batch, SimpleNamespace(set_counts=counts.update), bs)
    for name, buf in runner.forward_vars.items():
        buf.copy_to_gpu(counts[name])
    assert batch.logprob_rows.identity

    gpu_logits, gpu_ids = logits.cuda(), ids.cuda()
    with patch.object(
        token_logprobs, "_score_rows", wraps=token_logprobs._score_rows
    ) as score:
        values, candidates, actual_ranks = gather_token_logprobs(
            gpu_logits, gpu_ids, batch, rows=batch.logprob_rows
        )
    score.assert_called_once_with(gpu_logits, None, ANY, k)
    expected = torch.cat((sampled, top), dim=-1)
    torch.testing.assert_close(values.cpu().double(), expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(candidates.cpu(), top_ids.int())
    torch.testing.assert_close(actual_ranks.cpu(), ranks)


def test_scoring_batch_transitions_and_snapshot():
    # Exercise the scorer across the shapes a live mixed workload
    # changes between: prefill, zero-draft, ragged decode, and masked snapshots.
    for bs, drafts, k, snapshot in [
        (1, None, 0, False),
        (4, None, 5, False),
        (1, 0, 0, False),
        (4, 3, 20, False),
        (1, 5, 1, False),
        (4, None, 20, True),
        (1, None, 0, True),
        (4, 2, 5, True),
    ]:
        width = 1 if drafts is None else drafts + 1
        logits = torch.randn(bs * width, 257)
        # Exact ties must keep the established strictly-greater rank semantics.
        logits[:, :2] = 3.0
        ids = torch.zeros((bs, width), dtype=torch.int32)
        batch = SimpleNamespace(
            return_logprobs=[i % 2 == 0 for i in range(bs)],
            top_logprobs=[k] * bs,
        )
        if drafts is None:
            md = None
        else:
            md = SimpleNamespace(
                cu_num_draft_tokens=torch.arange(1, bs + 1) * drafts,
                num_draft_tokens_np=np.full(bs, drafts),
                target_logits_indices=torch.tensor(
                    [i * width + j for i in range(bs) for j in range(drafts)],
                    dtype=torch.long,
                ),
                bonus_logits_indices=torch.arange(bs) * width + drafts,
            )
            ids[:, 1:] = -1
        expected = gather_token_logprobs(logits.unsqueeze(1), ids, batch, md)
        gpu_md = (
            None
            if md is None
            else SimpleNamespace(
                **{
                    name: value.cuda() if isinstance(value, torch.Tensor) else value
                    for name, value in vars(md).items()
                }
            )
        )
        gpu_logits = logits.cuda().unsqueeze(1)
        saved = capture_token_logits(gpu_logits, batch, gpu_md) if snapshot else None
        if snapshot:
            gpu_logits.fill_(-100)  # Scores must use pre-mask rows.
        actual = gather_token_logprobs(
            gpu_logits, ids.cuda(), batch, gpu_md, snapshot=saved
        )
        # CPU and GPU topk may order exact ties differently. Scores and ranks
        # must agree; each returned ID must belong to that same tied score.
        for index in (0, 2):
            torch.testing.assert_close(
                actual[index].cpu(), expected[index], atol=2e-5, rtol=1e-5
            )
        for compact, seq in enumerate(i for i in range(bs) if batch.return_logprobs[i]):
            for position in range(width):
                row = seq * width + position
                reference = logits[row].double().log_softmax(-1)
                candidates = actual[1][compact, position].cpu().long()
                assert len(set(candidates.tolist())) == k
                torch.testing.assert_close(
                    actual[0][compact, position, 1:].cpu().double(),
                    reference[candidates],
                    atol=2e-5,
                    rtol=1e-5,
                )


def test_staged_row_plan_needs_no_pageable_h2d_or_readback(monkeypatch):
    batch = SimpleNamespace(
        return_logprobs=[False, True],
        logprob_request_indices=torch.tensor([1], device="cuda"),
    )
    metadata = SimpleNamespace(
        num_draft_tokens_np=np.array([0, 2]),
        cu_num_draft_tokens=torch.tensor([0, 2], device="cuda"),
        target_logits_indices=torch.tensor([1, 2], device="cuda"),
        bonus_logits_indices=torch.tensor([0, 3], device="cuda"),
    )
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("row plan performed a host/device conversion")

        patch.setattr(torch, "tensor", forbidden)
        for method in ("cpu", "tolist", "item"):
            patch.setattr(torch.Tensor, method, forbidden)
        plan = _logprob_rows(batch, metadata, torch.device("cuda"), 4)
    assert plan.model_rows.tolist() == [1, 2, 3]
    assert plan.sample_rows.tolist() == [[0, 1, 2, 2]]
