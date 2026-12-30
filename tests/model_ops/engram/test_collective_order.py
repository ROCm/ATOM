# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One order on every rank for Engram's private TP all-gather and the forward's
TP collectives: unordered, the two deadlock the TP group. `start` decides it
once: core looks the rows up inline, its all-gather on the compute stream; the
vLLM plugin's fork waits for the all-gather. The streams, events and the
collective are fakes; what runs on which stream, in what order, is the check.

Against the stand-in AITER/Triton where they cannot run, so Pre Checkin (no
AITER, no Triton) runs this file."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import forward_context

with atom_without_aiter() as load:
    staging_mod = load("atom.model_ops.engram.device.staging")
    overrides = load("atom.plugin.vllm.v41_core_overrides")

LAYERS = (1, 14)


class Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_event(self, event):
        self.log.append((self.name, "wait", event.name))

    def wait_stream(self, stream):
        self.log.append((self.name, "join", stream.name))


class Event:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def record(self, stream=None):
        self.log.append(((stream or self.log.current).name, "record", self.name))


class Collective:
    def __init__(self, log):
        self.log = log

    def all_gather_reg(self, rows, out, dim):
        self.log.append((self.log.current.name, "all_gather"))


class Log(list):
    current = None


@pytest.fixture
def run(monkeypatch):
    """A prefill's staging on fake streams; `start`, `_assemble` and `join`
    the real ones."""
    log = Log()
    compute, side = Stream("compute", log), Stream("side", log)
    log.current = compute
    forward = forward_context.ForwardContext()
    forward.context = SimpleNamespace(is_prefill=True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: forward)
    monkeypatch.setattr(forward_context, "graph_records_single_stream", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: log.current)

    @contextmanager
    def on(stream):
        previous, log.current = log.current, stream
        try:
            yield
        finally:
            log.current = previous

    monkeypatch.setattr(torch.cuda, "stream", on)

    s = staging_mod.EngramStaging.__new__(staging_mod.EngramStaging)
    s.host = SimpleNamespace(layer_ids=LAYERS, device="cpu", _tp_group=object())
    s.host.embed_width, s.local_width = 8, 4
    s.lookup = torch.zeros(len(LAYERS) * 4 * s.local_width)
    s.gathered = torch.zeros(len(LAYERS) * 4 * s.host.embed_width)
    s.done = {layer: Event(f"done{layer}", log) for layer in LAYERS}
    s.collective = Collective(log)
    s.fallback_done = {}
    s.stream = side
    s.side_programs = 32
    s.step = SimpleNamespace(served_by_round=False)
    s._served = s._inline = False
    s._snapshot = lambda width, rows=None: log.append(
        (log.current.name, "snapshot" if rows is None else "snapshot+lookup")
    )
    s._advance_cursor = lambda width: log.append((log.current.name, "cursor"))
    s.gather = lambda *a, **k: log.append((log.current.name, "lookup"))
    s.uva = SimpleNamespace(row_ids=torch.zeros(len(LAYERS), 4, dtype=torch.int64))
    s._local_rows = lambda rows: rows
    rows = staging_mod.EngramStagedRows.__new__(staging_mod.EngramStagedRows)
    rows.staging, rows.width, rows._fallback_ready = s, 4, set()
    return SimpleNamespace(log=log, forward=forward, staging=s, rows=rows)


def reduce(run):
    """A TP collective of the forward, on the compute stream."""
    run.log.append((run.log.current.name, "reduce"))


INLINE = [
    ("compute", "snapshot+lookup"),
    ("compute", "cursor"),
    ("compute", "all_gather"),
] + [("compute", "record", f"done{layer}") for layer in LAYERS]


@pytest.mark.parametrize("tbo", [False, True])
def test_a_prefill_gathers_inline_ahead_of_the_reduces(run, tbo):
    run.rows.stage(tbo=tbo)
    reduce(run)
    run.rows.join()
    # nothing on the side stream: no fork to order, none to close
    assert run.log == INLINE + [("compute", "reduce")]
    assert run.staging._inline


@pytest.mark.parametrize("mode", ["record", "replay"])
def test_a_token_graph_gathers_inline_too(run, mode):
    run.forward.tr_graph = mode
    run.rows.stage()
    reduce(run)
    run.rows.join()
    assert run.log == INLINE + [("compute", "reduce")]


def test_without_the_private_gather_the_lookup_still_forks(run):
    run.staging.collective = None
    run.rows.stage()
    run.rows.join()
    assert run.log == [
        ("compute", "snapshot"),
        ("side", "join", "compute"),
        ("compute", "cursor"),
        ("side", "lookup"),
    ] + [("side", "record", f"done{layer}") for layer in LAYERS] + [
        ("compute", "join", "side"),
    ]


@pytest.mark.parametrize("private", [True, False])
def test_the_vllm_fork_waits_for_the_gather_at_once(run, private):
    # vLLM forks ahead of the embedding, whose TP reduce comes first; without
    # vLLM the capture break is the identity
    if not private:
        run.staging.collective = None
    overrides._prefetch(run.staging, 4)
    reduce(run)
    side = [("side", "join", "compute"), ("side", "lookup")]
    side += [("side", "all_gather")] * private
    side += [("side", "record", f"done{layer}") for layer in LAYERS]
    wait = [("compute", "wait", f"done{LAYERS[-1]}")] * private
    assert run.log == side + wait + [("compute", "reduce")]
