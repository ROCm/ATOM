# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode step's FP4 index rows through the indexer's own body, by the launches of
ATOM_INDEX_SCORE_TOPK_DECODE and by AITER's scorer, its top-k and the slot launch: the
ids of either against an exact top-k of exact logits, the cache slots against the ids.
Eagerly, and as the runner records a step, in a graph that then serves the steps of
other requests. Which steps go there: tests/test_index_decode_topk_fp4.py."""

import index_topk_fp4_reference as reference
import pytest
import torch

from atom.model_ops import sparse_indexer_chunk, stream_gemm
from atom.model_ops.attentions import aiter_mla
from atom.model_ops.index_stream import decode_topk_fp4 as kernels
from atom.model_ops.indexer import indexer_forward
from atom.utils.region_graph import ReqGraph, TokenGraph

TOPK, GROUP, REQUESTS, MODEL_LEN = 2048, 7, 6, 1 << 18
SAMPLED = reference.SAMPLED
STEPS = {
    "long and short contexts": (60000, 16000, 250000, 5100),
    "as many keys as are asked for, or fewer": (TOPK, TOPK + 3, 700, GROUP, 2100, 40),
    "too few for a sample, or just enough": (
        *(TOPK + 1, 3000, SAMPLED - 1, SAMPLED),
        *(SAMPLED + GROUP - 2, SAMPLED + GROUP - 1),
    ),
    "requests that start alike": (3000, 4700, 16000),
    "texts that end in loops": (60000, 150000, 40000, 100000),
}
LOOPS = {  # request, period, keys, places of a key that change
    "texts that end in loops": (
        *((0, 1, 20000, 0), (1, 7, 100000, 0)),
        *((2, 64, 30000, 0), (3, 1, 20000, 2)),
    )
}
SHARED = {"requests that start alike": ((0, 2), (1, 2))}  # a request and a longer one

pytestmark = pytest.mark.arch("gfx950")
both = pytest.mark.parametrize("launches", [True, False], ids=["launches", "aiter"])


class Server(reference.DecodeServer):
    """A server with the switch on or off, its launches' calls held to the engine's side
    of the contract and noted in `taken`."""

    def __init__(self, monkeypatch, block, next_n, launches):
        monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_DECODE", str(int(launches)))
        monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: 1)
        super().__init__(
            (aiter_mla, sparse_indexer_chunk, indexer_forward),
            monkeypatch,
            max_bs=REQUESTS,
            block_rows=block,
            next_n=next_n,
            max_model_len=MODEL_LEN,
            device="cuda",
        )
        self.taken, launch = [], kernels.topk_decode_fp4

        def checked(*args, **host):
            # A capture may read no value: the run before it was held to the same.
            if not torch.cuda.is_current_stream_capturing():
                reference.check_decode_call(kernels.workspace_elements, *args, **host)
            self.taken.append(len(args[0]))
            return launch(*args, **host)

        monkeypatch.setattr(kernels, "topk_decode_fp4", checked)

    def record(self, graph):
        """The layer into `graph` over the layout of a capture, after a run of it."""
        self.load_capture_layout()
        self.layer()
        assert not self.held.sparse_kv_indices[: REQUESTS * self.next_n].any()
        graph.record(self.layer, key="step")
        self.taken.clear()
        return graph


@pytest.fixture
def server(monkeypatch):
    """`server(launches, block, group)`: on a stream of its own, as a capture needs."""
    assert kernels.config_refusal(32, 128, TOPK, 128, GROUP) is None
    with torch.cuda.stream(torch.cuda.Stream()):
        yield lambda launches, block=128, group=GROUP: Server(
            monkeypatch, block, group, launches
        )


@both
@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("group", [1, GROUP])
@pytest.mark.parametrize("name", STEPS)
def test_a_layer_selects_the_best_keys_and_their_slots(
    server, name, group, block, launches
):
    step = server(launches, block, group)
    step.load(STEPS[name], loops=LOOPS.get(name, ()), shared=SHARED.get(name, ()))
    step.layer()
    assert step.taken == [len(STEPS[name]) * group] * launches
    step.check(running_bs=len(STEPS[name]))


OTHER_STEPS = ((3000, 150000, 16000), (90000, 2100, 700, 40000, 9, 60000), (250000,))


@both
@pytest.mark.parametrize("block", [64, 128])
def test_a_recorded_step_follows_its_requests(server, block, launches):
    """A request bucket's one graph serves every step of up to as many requests: their
    lengths, pages and slots, and which of them are padding, are read at each replay."""
    step = server(launches, block)
    graph = step.record(ReqGraph())
    for seed, contexts in enumerate(OTHER_STEPS):
        step.load(contexts, seed)
        graph.replay(key="step")
        step.check()
    assert step.taken == []  # no launch was made but the recorded ones
    step.load_padding()
    graph.replay(key="step")
    assert (step.ids == -1).all() and (step.held.sparse_kv_indices == -9).all()


@both
@pytest.mark.parametrize("length", [TOPK, SAMPLED, SAMPLED + GROUP - 1])
def test_a_recorded_step_follows_a_request_past_an_edge(server, length, launches):
    """A request grows by as many keys as a step may add, from fewer than the launches
    treat in another way to more. At `SAMPLED` that is so for its last row alone."""
    step = server(launches)
    graph = step.record(ReqGraph())
    for more in (-GROUP, -1, 0, 1, GROUP):
        step.load((length + more, 60000), seed=GROUP + more)
        graph.replay(key="step")
        step.check()


def test_a_recorded_step_follows_its_requests_where_aiter_keeps_it(server, monkeypatch):
    """The switch is on, yet the layer was recorded with AITER's scorer: what its launch
    is told of the step has to be rewritten at every one of them."""
    step = server(True)
    monkeypatch.setattr(kernels, "topk_refusal", lambda *a, **k: "a test's refusal")
    graph = step.record(ReqGraph())
    for seed, contexts in enumerate(OTHER_STEPS):
        step.load(contexts, seed)
        assert step.held.index_rows.launches
        graph.replay(key="step")
        step.check()


@both
def test_a_token_graph_is_one_segment_with_the_launches(server, launches):
    """AITER's scorer is a break of a token graph, since the step's requests fix its
    plan: the top-k and the slots behind it start another segment."""
    step = server(launches)
    graph = step.record(TokenGraph())
    segments, *_ = graph._buckets[None, "step"]
    assert segments.num_segments == (1 if launches else 2)
    step.load(OTHER_STEPS[1], 1)
    graph.replay(key="step")
    step.check()


def test_the_first_step_loads_nothing(server, monkeypatch):
    """The builder has built and loaded what its steps launch before the first one."""
    loaded, load = [], stream_gemm._load
    monkeypatch.setattr(
        stream_gemm, "_load", lambda *a: loaded.append(a[1]) or load(*a)
    )
    kernels._function.cache_clear()
    step = server(True)
    assert len(loaded) == len(kernels._KERNELS)
    step.load(OTHER_STEPS[0])
    step.layer()
    assert len(loaded) == len(kernels._KERNELS) and step.taken == [3 * GROUP]
