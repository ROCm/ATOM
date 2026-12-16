# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ratio_verify`'s verify plans (`launch_replay`): keyed by the batch's
structure and filter variant, fired with each step's values, without a
GPU."""

import pytest
import torch

pytest.importorskip("aiter", reason="ratio_verify reads aiter's launch internals")

from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.verify import ratio_verify as rv


def _verify_step(top_ks, top_ps, batch_size=4, vocab_size=1024):
    """A verify's (logits, batch) on CPU tensors, new ones a step."""
    logits = torch.zeros(batch_size * 3, vocab_size, dtype=torch.bfloat16)
    store = rv.SparseQStore(
        torch.zeros(batch_size * 2, 256, dtype=torch.int32),
        torch.zeros(batch_size * 2, 256),
        torch.zeros(batch_size * 2, 2, dtype=torch.int32),
    )
    ratio = rv.RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.zeros(batch_size, dtype=torch.int32),
        step=0,
        noise_stream_ids=torch.zeros(batch_size, dtype=torch.int32),
        temperatures=torch.ones(batch_size),
        top_ks=top_ks,
        top_ps=top_ps,
    )
    batch = rv._VerifyBatch(
        output_token_ids=torch.zeros(batch_size, 3, dtype=torch.int32),
        verify_outcome=torch.zeros(batch_size, dtype=torch.int32),
        cu_num_draft_tokens=torch.full((batch_size,), 2, dtype=torch.int32),
        input_ids=torch.zeros(batch_size * 3, dtype=torch.int64),
        filters=request_filters(top_ks, top_ps, batch_size),
        ratio=ratio,
    )
    return logits, batch


@pytest.fixture
def cpu_stream(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)


@pytest.mark.parametrize(
    "first, then",
    [((50, 0.9), (20, 0.7)), ((None, 0.95), (None, 0.5))],
)
def test_a_verify_plan_is_keyed_by_its_filters_not_their_values(
    cpu_stream, first, then
):
    step1 = _verify_step(*first)
    step2 = _verify_step(*then)
    launch = (3, 0, False)

    assert rv._launch_plan_key(*step1, launch) == rv._launch_plan_key(*step2, launch)
    values = rv._step_arg_values(*step2)
    filters = step2[1].filters.kernel_args
    assert (values["top_k_val"], values["top_p_val"]) == filters[1::2]
    assert values["logits"] == step2[0].data_ptr()


def test_a_verify_plan_key_tells_whether_a_batch_filters(cpu_stream):
    top_p = _verify_step(None, 0.9)
    top_k = _verify_step(50, None)
    unfiltered = _verify_step(None, None)
    launch = (3, 0, False)

    # Each request's top-k and top-p are read alike, an off one as no bound
    # (`sampling_request.request_filter`): a top-k batch and a top-p batch
    # share one plan, a batch without filters has its own.
    assert rv._launch_plan_key(*top_p, launch) == rv._launch_plan_key(*top_k, launch)
    assert rv._launch_plan_key(*top_p, launch) != rv._launch_plan_key(
        *unfiltered, launch
    )
