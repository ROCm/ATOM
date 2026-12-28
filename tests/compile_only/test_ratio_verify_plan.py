# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ratio_verify`'s verify plans (`launch_replay`): keyed by the batch's
structure, filter variant and bound count, fired with each step's values,
without a GPU."""

import pytest
import torch

from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.verify import ratio_verify as rv
from atom.model_ops.spec_sampling.verify.launch_keys import VerifyArg

NUM_VOCAB_SHARDS = 8
VOCAB_SHARD_SIZE = 128


def _all2all_logits(num_tokens: int, max_num_tokens: int) -> torch.Tensor:
    """A step's logits as the DP-sharded head's all2all leaves them
    (`ParallelLMHead._dp_sharded_logits`): the receive buffer
    ``(num_vocab_shards, max_num_tokens, vocab_shard_size)``, padded to the
    step's DP-agreed ``max_num_tokens``, read as the permuted view
    ``(num_tokens, num_vocab_shards, vocab_shard_size)``."""
    recv = torch.zeros(
        NUM_VOCAB_SHARDS, max_num_tokens, VOCAB_SHARD_SIZE, dtype=torch.bfloat16
    )
    return recv[:, :num_tokens].permute(1, 0, 2)


def _verify_step(top_ks, top_ps, batch_size=4, max_num_tokens=None):
    """A verify's (logits, batch) on CPU tensors, new ones a step, the logits
    padded to ``max_num_tokens`` (the step's tokens by default)."""
    num_tokens = batch_size * 3
    logits = _all2all_logits(num_tokens, max_num_tokens or num_tokens)
    store = rv.SparseQStore(
        torch.zeros(batch_size * 2, 256, dtype=torch.int32),
        torch.zeros(batch_size * 2, 256),
        torch.zeros(batch_size * 2, 2, dtype=torch.int32),
    )
    ratio = rv.RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.zeros(batch_size, dtype=torch.int32),
        step=0,
        noise_stream_ids=torch.zeros(batch_size, dtype=torch.int64),
        temperatures=torch.ones(batch_size),
        top_ks=top_ks,
        top_ps=top_ps,
    )
    batch = rv._VerifyBatch(
        output_token_ids=torch.zeros(batch_size, 3, dtype=torch.int32),
        verify_outcome=torch.zeros(batch_size, dtype=torch.int32),
        cu_num_draft_tokens=torch.full((batch_size,), 2, dtype=torch.int32),
        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
        filters=request_filters(top_ks, top_ps, batch_size),
        ratio=ratio,
    )
    return logits, batch


@pytest.fixture
def cpu_stream(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)


LAUNCH = (3, 0, False)


@pytest.mark.parametrize(
    "first, then",
    [((50, 0.9), (20, 0.7)), ((None, 0.95), (None, 0.5))],
)
def test_a_verify_plan_is_keyed_by_its_filters_not_their_values(
    cpu_stream, first, then
):
    step1 = _verify_step(*first)
    step2 = _verify_step(*then)

    assert rv._launch_plan_key(*step1, LAUNCH) == rv._launch_plan_key(*step2, LAUNCH)
    values = rv._step_arg_values(*step2, 7)
    filters = step2[1].filters.kernel_args
    assert (values[VerifyArg.TOP_K_VAL], values[VerifyArg.TOP_P_VAL]) == filters[1::2]
    assert values[VerifyArg.LOGITS] == step2[0].data_ptr()
    # The launch's tag is a step's value, never a plan's key.
    assert values[VerifyArg.LAUNCH_TAG] == 7


def test_a_verify_plan_key_tells_whether_a_batch_filters(cpu_stream):
    top_p = _verify_step(None, 0.9)
    top_k = _verify_step(50, None)
    unfiltered = _verify_step(None, None)

    # Each request's top-k and top-p are read alike, an off one as no bound
    # (`sampling_request.request_filter`): a top-k batch and a top-p batch
    # share one plan, a batch without filters has its own.
    assert rv._launch_plan_key(*top_p, LAUNCH) == rv._launch_plan_key(*top_k, LAUNCH)
    assert rv._launch_plan_key(*top_p, LAUNCH) != rv._launch_plan_key(
        *unfiltered, LAUNCH
    )


@pytest.mark.parametrize("one_bound", [(50, None), (50, 1.0), (None, 0.9)])
def test_a_verify_plan_key_tells_how_many_filters_bound(cpu_stream, one_bound):
    """The bound count picks the statistics' share with the width
    (`slices_per_tile`): of one filter variant, a batch of one bound and one
    of two keep plans apart; a top-p of 1.0 is off and bounds nothing."""
    one = _verify_step(*one_bound)
    two = _verify_step(50, 0.9)

    assert rv.filter_variant(one[1].filters) == rv.filter_variant(two[1].filters)
    assert rv._launch_plan_key(*one, LAUNCH) != rv._launch_plan_key(*two, LAUNCH)


def test_steps_padded_apart_share_a_plan_each_its_own_shard_stride(cpu_stream):
    """Two steps of one batch whose all2all buffers are padded to different
    ``max_num_tokens``: one key (the view's shape and token stride), each
    its own vocab shard stride, a step argument."""
    padded = [_verify_step(50, 0.9, max_num_tokens=m) for m in (12, 40)]
    strides = [logits.stride(1) for logits, _ in padded]

    assert strides == [12 * VOCAB_SHARD_SIZE, 40 * VOCAB_SHARD_SIZE]
    assert rv._launch_plan_key(*padded[0], LAUNCH) == rv._launch_plan_key(
        *padded[1], LAUNCH
    )
    assert [
        rv._step_arg_values(*step, 7)[VerifyArg.VOCAB_SHARD_STRIDE] for step in padded
    ] == strides
