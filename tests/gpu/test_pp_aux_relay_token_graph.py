# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A middle PP stage's DSpark aux relay on replayed prefill token graphs, on a
deterministic toy stage: every bucket recorded once per ring slot (as
`ModelRunner.record_pp_prefill_token_graphs` does), then replayed on fresh
inputs, slots and buckets interleaved. What the relay hands downstream (the
received block, then this stage's own taps) and the stage's output must be
bit-identical to the eager forward of the same rows, and a send already
handed over must not change when later replays write over the reserved rows.
Needs a GPU and AITER (the drafter chain): the GPU suite."""

import types
from unittest import mock

import pytest
import torch
from torch import nn

from atom.models.utils import PPMissingLayer
from atom.spec_decode import aux_capture as aux_capture_mod
from atom.spec_decode import drafter as drafter_mod
from atom.spec_decode import pp_aux_relay as relay_mod
from atom.utils import forward_context as fc_mod
from atom.utils import region_graph

H, SLOTS, BUCKETS = 256, 4, (128, 64)
_LIVE = {}


@region_graph.eager_region(live=lambda: {"scale": _LIVE["scale"]})
def _mix(x, scale):
    """A break whose `scale` a replay takes from the live step (as attention
    reads its own); an eager forward passes it."""
    return x * scale


class _Layer(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(
            (torch.randn(H, H, generator=g) / H**0.5).to("cuda", torch.bfloat16)
        )

    def forward(self, x):
        return torch.nn.functional.gelu(x @ self.w)


@region_graph.token_graph
class _Stage(nn.Module):
    """Layers 4..7 of 8 (a middle stage), a break after each layer."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [PPMissingLayer() for _ in range(4)] + [_Layer(i) for i in range(4, 8)]
        )
        self.embed_tokens = nn.Identity()

    def forward(self, x):
        for layer in self.layers[4:]:
            x = _mix(layer(x), _LIVE["scale"])
        return x


@pytest.fixture
def step():
    ctx = types.SimpleNamespace(
        is_draft=False,
        ubatch_token_offset=0,
        ubatch_token_order=None,
        is_prefill=True,
        forward_mode=None,
        step_rows=0,
    )
    fc = types.SimpleNamespace(
        context=ctx,
        tr_graph=None,
        token_graph_variant=None,
        main_stream=torch.cuda.current_stream(),
        in_hipgraph=False,
    )
    with (
        mock.patch.object(fc_mod, "get_forward_context", return_value=fc),
        mock.patch.object(drafter_mod, "get_forward_context", return_value=fc),
        mock.patch.object(aux_capture_mod, "get_forward_context", return_value=fc),
    ):
        yield fc


def _relay(stage):
    spec = drafter_mod.AuxCaptureSpec(
        layer_ids=(2, 5, 7), hidden_size=H, extract=lambda out, mod: out
    )
    group = types.SimpleNamespace(is_first_rank=False, is_last_rank=False)
    with mock.patch.object(relay_mod, "get_pp_group", return_value=group):
        relay = relay_mod.PPAuxRelay(spec, stage)
        relay.arm(stage)
    assert relay.incoming_ids == (2,) and relay.own_ids == (5, 7)
    return relay


def _inputs(seed, rows):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, H, generator=g, device="cuda", dtype=torch.bfloat16)
    received = torch.randn(rows, H, generator=g, device="cuda", dtype=torch.bfloat16)
    scale = torch.rand(1, generator=g, device="cuda", dtype=torch.bfloat16) + 0.5
    return x, received, scale


@pytest.mark.parametrize("compiled", [False, True])
@torch.inference_mode()
def test_replayed_aux_rows_match_the_eager_forward_bit_for_bit(step, compiled):
    """``compiled``: the stage's layers, tap hooks included, run under
    torch.compile (as the model does at the default compile level with
    --enforce-eager), compiled by the first forward below with `tr_graph`
    unset: the relay's buffer choice must not depend on the step's mode.

    Under inference mode, as `ModelRunner.forward` and the recording run:
    with autograd on, the first forward's copy into the reserved rows would
    make them require grad, a guard of the compiled hook would fail on the
    next forward, and Dynamo would recompile inside the capture."""
    stage = _Stage()
    relay = _relay(stage)
    # Reserved before anything is compiled, as `reserve_relay` does.
    relay.reserve(max(BUCKETS), "cuda", torch.bfloat16)
    if compiled:
        for i in range(4, 8):
            stage.layers[i] = torch.compile(stage.layers[i], dynamic=True)

    # Record: every slot, largest bucket first, a warmup forward before each.
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        for slot in range(SLOTS):
            for rows in BUCKETS:
                x, _, _LIVE["scale"] = _inputs(1000 + rows, rows)
                step.tr_graph, step.token_graph_variant = None, slot
                stage(x)
                step.tr_graph = "record"
                stage(x)
                relay.discard()
    torch.cuda.current_stream().wait_stream(capture)
    torch.cuda.synchronize()
    assert region_graph.TokenGraph.captured_sizes() == tuple(sorted(BUCKETS))

    kept = []
    for i in range(4 * SLOTS):
        rows = BUCKETS[i % 2] if i < 2 * SLOTS else BUCKETS[(i // 3) % 2]
        slot = (i * 3) % SLOTS
        x, received, _LIVE["scale"] = _inputs(i, rows)
        step.token_graph_variant = slot

        step.tr_graph = "replay"
        out = stage(x).clone()
        sent = relay.pack(received, rows)

        step.tr_graph = None
        eager_out = stage(x)
        eager_sent = relay.pack(received, rows)

        assert torch.equal(out, eager_out), (i, slot, rows)
        assert sent.shape == (rows, 3 * H)
        assert torch.equal(sent, eager_sent), (i, slot, rows)
        assert torch.equal(sent[:, :H], received)
        kept.append((sent, eager_sent.clone()))

    torch.cuda.synchronize()
    # Later replays wrote over the reserved rows; no earlier send moved.
    for i, (sent, expected) in enumerate(kept):
        assert torch.equal(sent, expected), i
