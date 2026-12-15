# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The QKV front chain across rollout sleep / wake: graph release and recapture, repeated.

Every wake recaptures the decode graphs (`release_cudagraphs`, then `_recapture_cudagraphs_if_needed`), and every
decode graph of up to 128 rows runs aiter's `qkv_chain_insert`. Its one-launch tier (up to 64 rows) keeps
cross-workgroup completion counters in aiter. Since ROCm/aiter#9074 that is one set per stream, shared by the eager
warmup forward and the capture that follows it on the capture stream (as `capture_cudagraph` runs them); before, every
captured graph took a set of 512 that was never returned, so the recapture failed and fell back to `enforce_eager` for
good, here at the 39th wake (12 one-launch graphs and the warmup stream a wake). ATOM manages no counters: this test only drives the
mixin's own release / recapture, 50 times, with a capture shaped like `capture_cudagraph`'s (a fresh capture stream per
pass, an eager warmup forward on it, then the recording on it), and checks that the runner stays on graphs and that a
replay after the last wake still equals the eager call.

GPU only (gfx950, aiter's chain kernels): the CPU job has no aiter to run.
"""

import pytest
import torch
from conftest import atom_config_double
from torch import nn

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

# The default decode capture sizes up to the chain's 128 rows (`Config`: 1-8, then every 16).
SIZES = list(range(1, 9)) + list(range(16, 129, 16))
WAKES = 50  # 50 x 12 one-launch graphs = 600 captures, past the 512 counter sets


class _Graphs:
    """A `ReqGraph` as the release sees it: real CUDA graphs by row count."""

    def __init__(self):
        self.graphs = {}

    def keys(self):
        return self.graphs.keys()

    def release_graphs(self):
        dropped = len(self.graphs)
        for g in self.graphs.values():
            g.reset()
        self.graphs.clear()
        return dropped


class _Chain:
    """One sparse layer's chain operands, a decode step of ``m`` rows each, through ATOM's qkv_chain module."""

    def __init__(self, qkv_chain):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        self.c = qkv_chain
        g = torch.Generator(device="cuda").manual_seed(0)
        w = (
            torch.randn(qkv_chain.N, qkv_chain.K, generator=g, device="cuda") * 0.05
        ).to(dtypes.fp8)
        w_scale = torch.randint(
            120,
            128,
            (qkv_chain.N, qkv_chain.K // 32),
            generator=g,
            dtype=torch.uint8,
            device="cuda",
        )
        self.weight = shuffle_weight(w, layout=(16, 16))
        self.scale = qkv_chain.chain_weight_scale(w_scale)
        self.norm = [
            (torch.randn(128, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
            for _ in range(4)
        ]
        self.cos_sin = torch.randn(4096, 64, generator=g, device="cuda").to(
            torch.bfloat16
        )
        self.ks = torch.tensor([0.5], device="cuda")
        self.vs = torch.tensor([0.7], device="cuda")
        self.kv = torch.zeros(64, 2, 128, 72, dtype=torch.uint8, device="cuda")
        self.ix = torch.zeros(64, 128, 72, dtype=torch.uint8, device="cuda")
        top = SIZES[-1]
        self.x = (torch.randn(top, qkv_chain.K, generator=g, device="cuda") * 2).to(
            torch.bfloat16
        )
        self.pos = torch.randint(
            0, 4000, (top,), generator=g, dtype=torch.int64, device="cuda"
        )
        # decode-shaped slots: requests of 8 consecutive tokens at scattered 32-token offsets
        bases = torch.randperm(64 * 128 // 32, generator=g, device="cuda")[: top // 8]
        self.slot = (bases[:, None] * 32 + torch.arange(8, device="cuda")).flatten()
        self.q = {
            m: torch.empty(m, 2048, dtype=torch.bfloat16, device="cuda") for m in SIZES
        }
        self.iq = {
            m: torch.empty(m, 128, dtype=torch.float8_e4m3fn, device="cuda")
            for m in SIZES
        }
        qkv_chain.warm(self.weight, self.scale)

    def __call__(self, m):
        codes, scales = self.c.quant_activation(self.x[:m])
        self.c.qkv_chain_insert(
            codes, scales, self.weight, self.scale, m, *self.norm, self.cos_sin, self.pos[:m],
            self.slot[:m], self.slot[:m], self.kv, self.ix, self.ks, self.vs, self.q[m], self.iq[m],
            num_heads=16, num_kv_heads=1, num_index_heads=1, eps=1e-6,
        )  # fmt: skip

    def outputs(self, m):
        return (
            self.q[m].clone(),
            self.iq[m].view(torch.uint8).clone(),
            self.kv.clone(),
            self.ix.clone(),
        )


def test_the_chain_survives_repeated_graph_release_and_recapture():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("aiter's QKV chain kernels are gfx950 only")
    from atom.model_ops.minimax_m3 import qkv_chain
    from atom.rollout.memory_manager import MemoryManagerMixin, release_cudagraphs

    chain = _Chain(qkv_chain)

    class _Runner(MemoryManagerMixin):
        """The mixin's surface; its capture records one decode graph per size, each running the chain."""

        def __init__(self):
            self._init_memory_manager()
            self.device = torch.device("cuda")
            self.label = "test"
            self.enforce_eager = False
            self.config = atom_config_double(
                enforce_eager=False, sleep_keeps_memory_resident=False
            )
            self.model = nn.Linear(4, 4, bias=False, device="cuda")
            self.kv_cache = chain.kv
            self.req_graph = _Graphs()
            self.captures = 0

        def capture_cudagraph(self):
            # as `ModelRunner.capture_cudagraph` under `graph_capture()`: a new stream per pass, and per bucket
            # a warmup forward on it, then the recording on it
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            pool = torch.cuda.graph_pool_handle()
            with torch.cuda.stream(stream):
                for m in SIZES:
                    chain(m)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        chain(m)
                    self.req_graph.graphs[m] = g
            torch.cuda.current_stream().wait_stream(stream)
            self.captures += 1

    runner = _Runner()
    runner.capture_cudagraph()
    for wake in range(WAKES):
        release_cudagraphs(runner)
        assert runner._graphs_released_for_sleep
        runner._recapture_cudagraphs_if_needed()
        assert (
            not runner.enforce_eager
        ), f"wake {wake}: the recapture fell back to eager"
    assert runner.captures == WAKES + 1

    for m in (1, 8, 64, 128):  # both tiers: one launch to 64 rows, split above
        chain.kv.zero_()
        chain.ix.zero_()
        chain(m)
        torch.cuda.synchronize()
        want = chain.outputs(m)
        chain.kv.zero_()
        chain.ix.zero_()
        runner.req_graph.graphs[m].replay()
        torch.cuda.synchronize()
        got = chain.outputs(m)
        assert all(
            torch.equal(a, b) for a, b in zip(want, got)
        ), f"{m} rows: replay != eager"
