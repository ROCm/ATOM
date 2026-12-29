# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A TBO decode step's micro-batches are cut by request, as its graphs are
recorded (`cut_decode_ubatches`): each takes half the bucket's requests and
half its running tokens, the same on every step of the bucket, so a recording
replays any of them, and its requests' tokens -- packed however this rank
scheduled them -- are gathered into that half and scattered back
(`decode_ubatch_token_order`). A recording replayed on a GPU:
`gpu.test_tbo_decode_ubatch_split`."""

import types

import numpy as np
import pytest
import torch
from tbo_decode_ubatch_split_helpers import forward_vars, split_decode_metadata

from atom.config import Config
from atom.utils.forward_context import Context, ForwardContext
from atom.utils.tbo.ubatch_splitting import (
    cut_decode_ubatches,
    decode_ubatch_token_order,
)
from atom.utils.tbo.ubatch_wrapper import UBatchWrapper


def test_a_decode_is_cut_by_request_into_equal_buckets():
    """Three requests of a 4-bucket: two in the first half, one and a padding
    request in the second, each half its own `running_bs`."""
    slices = cut_decode_ubatches(4, 8, np.array([2, 2, 2]))
    assert [s.request_slice for s in slices] == [slice(0, 2), slice(2, 3)]
    assert [s.running_bs for s in slices] == [2, 2]
    assert [s.token_slice for s in slices] == [slice(0, 4), slice(4, 8)]
    assert [s.scheduled_token_slice for s in slices] == [slice(0, 4), slice(4, 6)]
    assert [s.scheduled_tokens for s in slices] == [4, 2]


def test_shrunk_requests_fill_their_half_and_leave_padding():
    """Requests shorter than the bucket's `max_seqlen_q` (a DSpark q-bucket
    shrink) still split by request; each half pads past its own tokens."""
    slices = cut_decode_ubatches(4, 12, np.array([2, 1, 3]))
    assert [s.request_slice for s in slices] == [slice(0, 2), slice(2, 3)]
    assert [s.scheduled_token_slice for s in slices] == [slice(0, 3), slice(3, 6)]
    assert [(s.running_bs, s.running_tokens) for s in slices] == [(2, 6), (2, 6)]


def test_requests_that_overflow_a_half_are_refused():
    with pytest.raises(ValueError, match="do not fit"):
        cut_decode_ubatches(4, 4, np.array([2, 2, 2]))


def test_the_token_order_is_a_permutation_own_tokens_first():
    slices = cut_decode_ubatches(4, 12, np.array([2, 1, 3]))
    order = np.empty(12, dtype=np.int64)
    assert decode_ubatch_token_order(slices, 6, order) == 12
    assert order.tolist() == [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]


def test_the_merge_puts_each_token_back_where_it_was_packed():
    slices = cut_decode_ubatches(4, 12, np.array([2, 1, 3]))
    order = np.empty(12, dtype=np.int64)
    decode_ubatch_token_order(slices, 6, order)
    ub0 = torch.full((6, 2), 1.0)
    ub1 = torch.full((6, 2), 2.0)
    out = UBatchWrapper._merge_ubatch_outputs([ub0, ub1], torch.from_numpy(order))
    assert out[:, 0].tolist() == [1.0] * 3 + [2.0] * 3 + [1.0] * 3 + [2.0] * 3


def test_decode_tbo_makes_every_bucket_past_two_even():
    """The ladder a decode TBO deployment records holds only even buckets past
    2, so every bucket that splits halves into as many requests."""
    config = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 3, 4, 5, 7, 16]
        ),
        enable_tbo_decode=True,
    )
    assert Config.capture_sizes.fget(config) == [1, 2, 4, 6, 8, 16]
    config.enable_tbo_decode = False
    assert Config.capture_sizes.fget(config) == [1, 2, 3, 4, 5, 7, 16]


def test_micro_batch_contexts_read_their_tokens_and_counts_in_order():
    """A micro-batch's positions are its own tokens' and its scheduled count is
    its own requests', both off the step's token order; scratch is laid out
    end to end, so two in flight never share it."""
    slices = cut_decode_ubatches(4, 12, np.array([2, 1, 3]))
    metadata = split_decode_metadata(forward_vars(12, "cpu"), slices, 6)
    order = metadata.ubatch_token_order
    wrapper = UBatchWrapper(torch.nn.Identity(), types.SimpleNamespace())
    positions = torch.arange(12, dtype=torch.int64)
    parent = ForwardContext(
        attn_metadata=metadata,
        context=Context(
            positions=positions,
            scheduled_bs=3,
            scheduled_tokens=6,
            running_bs=4,
            running_tokens=12,
        ),
        ubatch_slices=slices,
    )
    children = [
        wrapper._make_ubatch_context(parent, s, i, positions[order], order).context
        for i, s in enumerate(slices)
    ]
    assert [c.scheduled_tokens for c in children] == [3, 3]
    assert [int(c.scheduled_tokens_gpu) for c in children] == [3, 3]
    assert [c.running_bs for c in children] == [2, 2]
    assert [c.ubatch_token_offset for c in children] == [0, 6]
    assert children[1].positions[:3].tolist() == [3, 4, 5]
    assert children[1].ubatch_token_order[:3].tolist() == [3, 4, 5]
