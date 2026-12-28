# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording of a TBO decode bucket replays every packing of its requests
like the unsplit step (`cut_decode_ubatches`, `decode_ubatch_token_order`)."""

import types

import numpy as np
import torch
from tbo_decode_ubatch_split_helpers import forward_vars, split_decode_metadata

from atom.utils.forward_context import Context, ForwardContext, get_forward_context
from atom.utils.tbo import ubatch_wrapper as wrapper_module
from atom.utils.tbo.ubatch_splitting import cut_decode_ubatches
from atom.utils.tbo.ubatch_wrapper import UBatchWrapper


class _TokenWise(torch.nn.Module):
    """A model computing each of its pass's scheduled tokens on its own, its
    other tokens zero, from the device count a recording replays."""

    def forward(self, input_ids, positions):
        scheduled = get_forward_context().context.scheduled_tokens_gpu
        tokens = torch.arange(input_ids.shape[0], device=input_ids.device)
        out = (input_ids * 1000 + positions).to(torch.float32)
        return torch.where(tokens < scheduled, out, 0.0)[:, None]


def test_a_split_step_replays_its_recording_like_the_whole_step(monkeypatch):
    """One recording of the bucket serves steps whose requests are packed
    differently: each returns what the unsplit step does, token for token."""
    running_bs, running_tokens = 4, 20
    var = forward_vars(running_tokens, "cuda")
    builder = types.SimpleNamespace(
        ubatch_forward=lambda metadata: torch.cuda.stream(torch.cuda.current_stream()),
    )
    wrapper = UBatchWrapper(_TokenWise(), builder)
    input_ids = torch.zeros(running_tokens, dtype=torch.int64, device="cuda")
    positions = torch.zeros_like(input_ids)
    current = {}
    monkeypatch.setattr(wrapper_module, "get_forward_context", lambda: current["ctx"])

    def step(lengths):
        slices = cut_decode_ubatches(running_bs, running_tokens, lengths)
        scheduled_tokens = int(lengths.sum())
        current["ctx"] = ForwardContext(
            attn_metadata=split_decode_metadata(var, slices, scheduled_tokens),
            context=Context(
                positions=None,
                scheduled_bs=len(lengths),
                scheduled_tokens=scheduled_tokens,
                running_bs=running_bs,
                running_tokens=running_tokens,
            ),
            ubatch_slices=slices,
        )
        input_ids.copy_(torch.randint(1, 100, (running_tokens,)))
        positions.copy_(torch.randint(0, 999, (running_tokens,)))
        return scheduled_tokens

    step(np.array([5, 5, 5, 5]))
    wrapper(input_ids, positions)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = wrapper(input_ids, positions)
    for lengths in (
        np.array([3, 3, 3]),
        np.array([1, 5, 2, 5]),
        np.array([5, 5, 5, 5]),
    ):
        scheduled = step(lengths)
        eager = wrapper(input_ids, positions)
        graph.replay()
        whole = (input_ids * 1000 + positions).to(torch.float32)[:, None]
        whole[scheduled:] = 0.0
        torch.testing.assert_close(eager, whole, rtol=0, atol=0)
        torch.testing.assert_close(recorded, whole, rtol=0, atol=0)
