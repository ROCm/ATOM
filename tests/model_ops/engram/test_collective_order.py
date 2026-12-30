# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One order on every rank for Engram's private TP all-gather and the forward's
TP collectives: unordered, the two deadlock the TP group. `start` / `consume`
decide it once, for every path: only the lookup forks, and the all-gather is
the step's first `consume`'s, on the compute stream, after a wait on the
lookup. The streams, events and the collective are fakes; what runs on which
stream, in what order, is the check.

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
    """A prefill's staging on fake streams; `start`, `_assemble`, `consume`
    and `join` the real ones."""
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
    s.looked_up = Event("looked_up", log)
    s.collective = Collective(log)
    s.fallback_done = {}
    s.stream = side
    s.side_programs = 32
    s.step = SimpleNamespace(served_by_round=False)
    s._served = s._inline = s._gather_pending = False
    s._snapshot = lambda width, rows=None: log.append(
        (log.current.name, "snapshot" if rows is None else "snapshot+lookup")
    )
    s._advance_cursor = lambda width: log.append((log.current.name, "cursor"))
    s.gather = lambda *a, **k: log.append((log.current.name, "lookup"))
    s.uva = SimpleNamespace(row_ids=torch.zeros(len(LAYERS), 4, dtype=torch.int64))
    s._local_rows = lambda rows: rows
    rows = staging_mod.EngramStagedRows.__new__(staging_mod.EngramStagedRows)
    dict.update(rows, {layer: None for layer in LAYERS})
    rows.staging, rows.width, rows._fallback_ready = s, 4, set()
    return SimpleNamespace(log=log, forward=forward, staging=s, rows=rows)


def reduce(run):
    """A TP collective of the forward, on the compute stream."""
    run.log.append((run.log.current.name, "reduce"))


def layers(run, consume):
    """Layer 0 (no Engram) and the two Engram layers, each consuming its rows
    (`consume(layer)`) ahead of its own TP collective."""
    reduce(run)
    for layer in LAYERS:
        consume(layer)
        reduce(run)


def collectives(log):
    return [entry for entry in log if entry[-1] in ("reduce", "all_gather")]


FORK = [
    ("compute", "snapshot"),
    ("side", "join", "compute"),
    ("compute", "cursor"),
    ("side", "lookup"),
    ("side", "record", "looked_up"),
]
# layer 0's reduce, then the first Engram layer gathers before its own
GATHERED = [
    ("compute", "reduce"),
    ("compute", "wait", "looked_up"),
    ("compute", "all_gather"),
    ("compute", "reduce"),
    ("compute", "reduce"),
]
# what every rank issues, in this order, on the compute stream
ORDER = [("compute", "reduce"), ("compute", "all_gather")] + [("compute", "reduce")] * 2


def test_a_prefill_forks_the_lookup_and_gathers_at_the_first_layer(run):
    run.rows.stage()
    layers(run, run.rows.get)
    run.rows.join()
    assert run.log == FORK + GATHERED + [("compute", "join", "side")]
    assert collectives(run.log) == ORDER
    assert not run.staging._gather_pending


def tbo_ubatches(run):
    """Two TBO micro-batches sharing the step's rows: each reads the first
    Engram layer, then issues its TP all-reduce on the comm stream
    (ATOM_TBO_TP_AR_MODE=overlap), micro-batch 1's read while 0's reduce
    may still run; the two threads interleave differently on every rank."""
    comm = Stream("comm", run.log)
    for _ in range(2):
        run.rows.get(LAYERS[0])
        previous, run.log.current = run.log.current, comm
        reduce(run)
        run.log.current = previous


def test_tbo_issues_nothing_on_the_private_gather(run):
    # The micro-batches would issue the all-gather on the compute stream while
    # the partner's reduce is on the comm stream: no cross-rank order.
    # Unreachable (V4.1 TBO needs DP attention, whose TP group is one rank and
    # builds no collective), so the TBO stage refuses it before any work.
    with pytest.raises(RuntimeError, match="does not support TBO"):
        run.rows.stage(tbo=True)
    assert run.log == []
    assert not run.staging._gather_pending


def test_tbo_without_the_private_gather_keeps_every_collective_off_the_step(run):
    # what V4.1 TBO runs: DP attention, a one-rank TP group, no collective
    run.staging.collective = None
    run.staging.host._tp_group = None
    run.staging.host.buffers = {
        layer: SimpleNamespace(gpu=torch.zeros(4, run.staging.local_width))
        for layer in LAYERS
    }
    run.rows.stage(tbo=True)
    tbo_ubatches(run)
    run.rows.join()
    assert [e for e in run.log if e[-1] == "all_gather"] == []
    assert collectives(run.log) == [("comm", "reduce")] * 2


@pytest.mark.parametrize("mode", ["record", "replay"])
def test_a_token_graph_takes_the_same_order(run, mode):
    run.forward.tr_graph = mode
    run.rows.stage()
    layers(run, run.rows.get)
    run.rows.join()
    assert run.log == FORK + GATHERED + [("compute", "join", "side")]


@pytest.mark.parametrize("why", ["decode", "single_stream"])
def test_an_inline_lookup_gathers_at_the_first_layer_too(run, monkeypatch, why):
    if why == "decode":
        run.forward.context.is_prefill = False
    else:
        monkeypatch.setattr(
            forward_context, "graph_records_single_stream", lambda: True
        )
    run.rows.stage()
    layers(run, run.rows.get)
    run.rows.join()
    # nothing on the side stream: no fork to order, none to close
    assert (
        run.log
        == [
            ("compute", "snapshot+lookup"),
            ("compute", "cursor"),
            ("compute", "record", "looked_up"),
        ]
        + GATHERED
    )
    assert collectives(run.log) == ORDER


def test_one_gather_a_step_whichever_layer_reads_first(run):
    run.rows.stage()
    # token views and repeated reads, the later layer first
    for layer in (14, 1, 14, 1):
        run.rows.get(layer)
    run.rows.join()
    assert run.log == FORK + [
        ("compute", "wait", "looked_up"),
        ("compute", "all_gather"),
        ("compute", "join", "side"),
    ]
    # the next step gathers again
    del run.log[:]
    run.rows.stage()
    run.rows.get(1)
    assert collectives(run.log) == [("compute", "all_gather")]


def test_a_served_step_gathers_nothing(run):
    run.staging.step.served_by_round = True
    run.rows.stage()
    layers(run, run.rows.get)
    run.rows.join()
    assert run.log == [("compute", "cursor")] + [("compute", "reduce")] * 3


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


@pytest.mark.parametrize("joined_first", [False, True])
def test_the_vllm_plugin_takes_the_same_order(run, joined_first):
    # vLLM stages ahead of the embedding, whose TP reduce comes first; a FULL
    # step joins the fork before the forward. Without vLLM the capture break
    # is the identity.
    staging = run.staging
    staging.__class__ = overrides.VllmEngramStaging
    staging.start(4)
    if joined_first:
        staging.join()
    reduce(run)
    layers(run, lambda layer: staging.consume(layer, 4))
    staging.join()
    side = [
        ("compute", "snapshot"),
        ("compute", "cursor"),
        ("side", "join", "compute"),
        ("side", "lookup"),
        ("side", "record", "looked_up"),
    ]
    if joined_first:
        expected = side + [("compute", "join", "side"), ("compute", "reduce")]
        expected += [g for g in GATHERED if g[1] != "wait"]
    else:
        expected = side + [("compute", "reduce")] + GATHERED
        expected += [("compute", "join", "side")]
    assert run.log == expected
    assert collectives(run.log) == [("compute", "reduce")] + ORDER
