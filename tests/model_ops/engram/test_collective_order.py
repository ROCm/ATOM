# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One order on every rank for Engram's side-stream all-gather and the
forward's TP reduces: unordered, the two deadlock the TP group. The streams
and events are fakes; what waits on what is the check.

Against the stand-in AITER/Triton where they cannot run, so Pre Checkin (no
AITER, no Triton) runs this file."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import forward_context

with atom_without_aiter() as load:
    ordering = load("atom.model_ops.engram.ordering")
    attention_mod = load("atom.models.deepseek_v41.attention")
    staging_mod = load("atom.model_ops.engram.device.staging")
    overrides = load("atom.plugin.vllm.v41_core_overrides")

# the three ways out of the attention: a BF16 wo_a, wo_a's fused quant, neither
PATHS = ("bf16", "fused_quant", "plain")


class Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_event(self, event):
        self.log.append((self.name, "wait", event))

    def wait_stream(self, stream):
        self.log.append((self.name, "join", stream.name))


@pytest.fixture
def run(monkeypatch):
    """A prefill's staging on fake streams, `start` the real one."""
    log = []
    compute = Stream("compute", log)
    forward = forward_context.ForwardContext()
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: forward)
    monkeypatch.setattr(forward_context, "graph_records_single_stream", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: compute)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(ordering, "_gather_done", None)
    for name in (
        "batched_gemm_a8w8_mxscale_bpreshuffle",
        "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant",
    ):
        pair = name.endswith("fused_quant")
        monkeypatch.setattr(
            attention_mod,
            name,
            lambda *a, pair=pair, **k: (ROWS, ROWS) if pair else ROWS,
            raising=False,
        )

    s = staging_mod.EngramStaging.__new__(staging_mod.EngramStaging)
    s.host = SimpleNamespace(layer_ids=(1, 14), device="cpu")
    s.done = {1: "done1", 14: "done14"}
    s.collective = object()
    s.fallback_done = {}
    s.stream = Stream("side", log)
    s.side_programs = 32
    s.step = SimpleNamespace(served_by_round=False)
    s._snapshot = s._advance_cursor = lambda *a: None
    s._lookup = lambda width, **k: log.append("lookup+gather")
    rows = staging_mod.EngramStagedRows.__new__(staging_mod.EngramStagedRows)
    rows.staging, rows.width, rows._fallback_ready = s, 4, set()
    return SimpleNamespace(log=log, forward=forward, staging=s, rows=rows)


ROWS = torch.zeros(1, 1, 32)
FORK = [("side", "join", "compute"), "lookup+gather"]
WAIT = ("compute", "wait", "done14")
JOIN = ("compute", "join", "side")


def reduce(run, layer=0, path="plain"):
    """The end of a layer's attention, up to `wo_b` with its TP reduce."""
    a = attention_mod.Attention.__new__(attention_mod.Attention)
    torch.nn.Module.__init__(a)
    a.spec = SimpleNamespace(layer_id=layer)
    a.groups, a.o_rank, a.heads, a.head_dim = 1, 32, 1, 32
    a.wo_a = SimpleNamespace(
        runs_bf16=path == "bf16", weight=torch.zeros(32, 32), weight_scale=ROWS
    )
    a._fuse_woa_quant = path == "fused_quant"
    a.wo_b = lambda *_, **__: run.log.append("reduce")
    if path == "bf16":
        a._project_out(ROWS, lambda x, *_, **__: x, torch.zeros(1))
    else:
        a._project_quantized_out(ROWS, ROWS, (1,), torch.float32)


@pytest.mark.parametrize("path", PATHS)
def test_layer_0_waits_for_the_gather_once(run, path):
    run.rows.stage()
    assert run.log == FORK  # the compute before the reduce still overlaps
    reduce(run, path=path)
    reduce(run, layer=1, path=path)
    run.rows.join()
    assert run.log == FORK + [WAIT, "reduce", "reduce", JOIN]


@pytest.mark.parametrize("mode", ["record", "replay"])
def test_a_token_graph_waits_before_it_runs(run, mode):
    run.forward.tr_graph = mode
    run.rows.stage()
    assert run.log == FORK + [WAIT]
    reduce(run)
    assert run.log == FORK + [WAIT, "reduce"]


def test_tbo_waits_before_the_workers(run):
    run.rows.stage(tbo=True)
    assert run.log == FORK + [WAIT]
    reduce(run)
    assert run.log == FORK + [WAIT, "reduce"]


def test_without_a_private_gather_nothing_waits(run):
    run.staging.collective = None
    run.rows.stage()
    reduce(run)
    assert run.log == FORK + ["reduce"]


def test_a_join_before_any_reduce_leaves_no_wait(run):
    run.rows.stage()
    run.rows.join()
    reduce(run)
    assert run.log == FORK + [JOIN, "reduce"]


def test_a_trace_leaves_the_wait_to_the_run(run, monkeypatch):
    run.rows.stage()
    with monkeypatch.context() as tracing:
        tracing.setattr(torch.compiler, "is_compiling", lambda: True)
        ordering.wait_side_gather()
    assert run.log == FORK
    reduce(run)
    assert run.log == FORK + [WAIT, "reduce"]


@pytest.mark.parametrize("private", [True, False])
def test_the_vllm_fork_waits_at_once(run, private):
    # vLLM forks ahead of the embedding, whose TP reduce comes first; without
    # vLLM the capture break is the identity
    if not private:
        run.staging.collective = None
    overrides._prefetch(run.staging, 4)
    assert run.log == FORK + [WAIT] * private
