# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DSPARK_TAPS_BY_REF: a decode graph's hidden states and the DSpark
draft's taps read where the graph wrote them, not copied into the capture
buffers.

CPU only, a forward's recording stood in by its call:
  * `keep_taps`: which all-reduce output is kept in place of a buffer's rows, and
    which is still written into the buffer;
  * MiniMax-M3: what a tapped layer registers, that the drafter's hook then
    writes nothing, and which calls run the eager forward;
  * `TokenGraph.hold`: kept as long as the recording, no longer;
  * `ModelRunner`: what a replay hands the head and the draft, that the next eager
    step reads the capture buffers again, and when the switch is declined;
  * off: today's copies.
"""

import logging
import types
import weakref

import pytest
import torch
from aiter_stub import atom_without_aiter

H, ROWS, CAPACITY = 8, 6, 32
SWITCH = "ATOM_DSPARK_TAPS_BY_REF"


@pytest.fixture
def mods(monkeypatch):
    import os

    if not hasattr(os, "getuid"):  # an import on the way reads it
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            taps=load("atom.utils.residual_taps"),
            graph=load("atom.utils.region_graph"),
            drafter=load("atom.spec_decode.drafter"),
            runner=load("atom.model_engine.model_runner"),
            m3=load("atom.models.minimax_m3.model"),
        )


def _buffers(n=3):
    return [torch.zeros(CAPACITY, H, dtype=torch.bfloat16) for _ in range(n)]


def _value(rows=ROWS, dtype=torch.bfloat16):
    return torch.randn(rows, H).to(dtype)


# ---- keep_taps ----------------------------------------------------------------


def test_outside_keep_taps_a_layer_registers_its_buffer(mods):
    (buf,) = _buffers(1)
    assert not mods.taps.keeping_taps()
    assert mods.taps.tap_sink(buf) is buf


def test_the_whole_forwards_output_is_the_tap(mods):
    bufs, value = _buffers(), _value()
    with mods.taps.keep_taps(ROWS) as kept:
        assert mods.taps.keeping_taps()
        mods.taps.tap_sink(bufs[1])[slice(0, ROWS)] = value
    assert not mods.taps.keeping_taps()
    assert len(kept) == 1 and not bufs[1].any()
    first, second, third = kept.of(bufs)
    assert second is value
    # a tap no all-reduce of the forward wrote: the rows its hook wrote
    assert first.data_ptr() == bufs[0].data_ptr() and first.shape == (ROWS, H)
    assert third.data_ptr() == bufs[2].data_ptr() and third.shape == (ROWS, H)


@pytest.mark.parametrize(
    "rows, value",
    [
        (slice(0, 2), lambda: _value(2)),  # one of two micro-batches
        (slice(2, ROWS), lambda: _value(4)),
        (torch.arange(ROWS), _value),  # packed positions
        (slice(0, ROWS), lambda: _value(dtype=torch.float32)),
    ],
)
def test_anything_else_is_written_into_the_buffer(mods, rows, value):
    (buf,), value = _buffers(1), value()
    with mods.taps.keep_taps(ROWS) as kept:
        mods.taps.tap_sink(buf)[rows] = value
    assert len(kept) == 0
    assert torch.equal(buf[rows], value.to(buf.dtype))
    assert kept.of([buf])[0].data_ptr() == buf.data_ptr()


def test_an_error_in_the_recording_closes_it(mods):
    with pytest.raises(ValueError), mods.taps.keep_taps(ROWS):
        raise ValueError
    assert not mods.taps.keeping_taps()


# ---- the MiniMax-M3 target ------------------------------------------------------


def _layer(m3, monkeypatch, buf, *, moe_layer=True, tail_in_ar=True):
    layer = object.__new__(m3.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer = moe_layer
    layer._tap_buf, layer._tap_idx = buf, 4
    if moe_layer:
        moe = object.__new__(m3.MiniMaxM3MoE)
        torch.nn.Module.__init__(moe)
        moe._tail_in_ar, moe._use_dual_stream, moe.tp_mega = tail_in_ar, True, False
        moe._owner_layer = weakref.ref(layer)
        layer.block_sparse_moe = moe
    return layer


@pytest.fixture
def tap_value(mods, monkeypatch):
    """The op the drafter's hook runs on a tapped layer, called or not."""
    calls = []

    def op(hidden, residual, idx):
        calls.append(idx)
        return hidden + residual

    monkeypatch.setattr(
        torch.ops.aiter, "minimax_m3_dspark_tap_value", op, raising=False
    )
    return calls


@pytest.mark.parametrize(
    "rows, left_to_the_next_ar", [(8, True), (128, True), (129, False)]
)
def test_the_hook_writes_nothing_while_a_decode_forwards_taps_are_kept(
    mods, monkeypatch, tap_value, rows, left_to_the_next_ar
):
    layer = _layer(mods.m3, monkeypatch, _buffers(1)[0])
    output = torch.ones(rows, H), torch.ones(rows, H)
    with mods.taps.keep_taps(rows):
        got = layer.aux_hidden_state(output)
    assert (got is None) is left_to_the_next_ar
    assert tap_value == ([] if left_to_the_next_ar else [4])
    # outside, the op decides, as ever
    assert layer.aux_hidden_state(output) is not None


def test_a_layer_no_all_reduce_taps_keeps_the_hook(mods, monkeypatch, tap_value):
    layer = _layer(mods.m3, monkeypatch, _buffers(1)[0], tail_in_ar=False)
    with mods.taps.keep_taps(ROWS):
        assert layer.aux_hidden_state((_value(), _value())) is not None
    assert tap_value == [4]


@pytest.mark.parametrize("kept", [False, True])
def test_what_a_tapped_layer_hands_the_next_all_reduce(mods, monkeypatch, kept):
    """The buffer, or while the taps are kept its stand-in: the all-reduce's
    ``buffer[rows] = residual output`` then keeps that output."""
    import contextlib
    import sys

    (buf,), registered = _buffers(1), []
    layer = _layer(mods.m3, monkeypatch, buf)
    tail = types.ModuleType("aiter.ops.flydsl.moe_deferred_tail")
    tail.register_residual_tap = lambda out, b, rows: registered.append((out, b, rows))
    monkeypatch.setattr(mods.m3, "_log_once", lambda *a, **k: None)
    context = types.SimpleNamespace(
        is_draft=False, ubatch_token_order=None, ubatch_token_offset=0
    )
    for module in ("atom.utils.forward_context", mods.m3.__name__):
        monkeypatch.setattr(
            sys.modules[module],
            "get_forward_context",
            lambda: types.SimpleNamespace(context=context),
        )
    out, value = _value(), _value()
    with mods.taps.keep_taps(ROWS) if kept else contextlib.nullcontext() as taps:
        with monkeypatch.context() as here:  # back before the stand-ins go
            here.setitem(sys.modules, tail.__name__, tail)
            layer.block_sparse_moe._tap_to_next_ar(out)
        ((tapped, sink, rows),) = registered
        sink[rows] = value
    assert tapped is out and rows == slice(0, ROWS)
    if kept:
        assert taps.of([buf])[0] is value and not buf.any()
    else:
        assert sink is buf and torch.equal(buf[:ROWS], value)


@pytest.mark.parametrize(
    "kept, rows, tail_in_ar, want",
    [
        (True, 40, True, True),
        (True, 200, True, False),  # past the rows an all-reduce taps
        (True, 40, False, False),  # one tapped layer copies: the compiled code
        (False, 40, True, False),  # an eager step, or the switch off
    ],
)
def test_only_a_forward_whose_taps_are_all_kept_runs_eagerly(
    mods, monkeypatch, kept, rows, tail_in_ar, want
):
    import contextlib

    m3 = mods.m3
    model = object.__new__(m3.MiniMaxM3Model)
    torch.nn.Module.__init__(model)
    plain = types.SimpleNamespace()  # a layer without a tap
    model.layers = [
        plain,
        _layer(m3, monkeypatch, _buffers(1)[0]),
        _layer(m3, monkeypatch, _buffers(1)[0], tail_in_ar=tail_in_ar),
    ]
    model.start_layer, model.end_layer, model._qkv_chain_rows = 0, 3, None
    ids = torch.zeros(rows)
    with mods.taps.keep_taps(rows) if kept else contextlib.nullcontext():
        assert model.runs_eager(ids, ids) is want
    model.layers = [plain]
    with mods.taps.keep_taps(rows):
        assert model.runs_eager(ids, ids) is False  # nothing tapped: nothing to keep


# ---- the recording ---------------------------------------------------------------


@pytest.fixture
def req_graph(mods, monkeypatch):
    """A `ReqGraph` whose recording is the forward's call and whose replay runs
    it again into the same tensors, as a graph does."""
    rg = mods.graph
    monkeypatch.setattr(rg, "weak_ref_tensor", lambda t: t.view_as(t))
    monkeypatch.setattr(rg, "weak_ref_tensors", lambda t: t)
    monkeypatch.setattr(rg, "drain_nccl_works", lambda: None)
    monkeypatch.setattr(rg, "graph_pool", object)

    def record(fn, *args, pool=None, **kwargs):
        def replay():
            # the forward's tensors rewritten in place, its buffers' rows by itself
            for old, new in zip(fn.made, fn.make()):
                old.copy_(new)

        return types.SimpleNamespace(replay=replay), fn(*args, **kwargs)

    class Graph(rg.ReqGraph):
        _record = staticmethod(record)

    return Graph()


class _Forward:
    """A target forward: new hidden states and new taps every run, each tap handed
    to ``sinks`` as an all-reduce does. ``made``: the tensors it wrote them in."""

    def __init__(self, sinks, rows=ROWS):
        self.sinks, self.rows, self.made = sinks, rows, []

    def make(self):
        return [_value(self.rows) for _ in range(1 + len(self.sinks()))]

    def __call__(self):
        self.made = self.make()
        for sink, tap in zip(self.sinks(), self.made[1:]):
            sink[slice(0, self.rows)] = tap
        return self.made[0]


def test_what_is_held_goes_with_its_recording(req_graph):
    fn = lambda: torch.zeros(2)
    fn.made, fn.make = [], list
    with pytest.raises(KeyError):
        req_graph.hold("a", torch.zeros(1))
    req_graph.record(fn, key="a")
    req_graph.record(fn, key="a", phase="p")
    a, b = torch.arange(3.0), torch.arange(4.0)
    req_graph.hold("a", (a, (b,)))
    got, (inner,) = req_graph.held("a")
    assert got is not a and torch.equal(got, a) and torch.equal(inner, b)
    assert req_graph.held("a", "p") is None and req_graph.held("b") is None
    req_graph.record(fn, key="a")  # recorded again: the old tensors are not its own
    assert req_graph.held("a") is None
    req_graph.hold("a", a)
    assert req_graph.release_graphs() == 2
    assert req_graph.held("a") is None


# ---- the runner ------------------------------------------------------------------


@pytest.fixture
def runner(mods, req_graph):
    """A `ModelRunner` with a drafter of three taps, as `capture_cudagraph` leaves
    it when the graphs hold their outputs."""

    class Taps(mods.drafter.Drafter):
        _propose = _resolve_mtp_k = None

    drafter = object.__new__(Taps)
    drafter._aux_buffers = _buffers()
    r = object.__new__(mods.runner.ModelRunner)
    r.drafter, r.req_graph = drafter, req_graph
    r.forward_vars = {"outputs": torch.zeros(CAPACITY, H, dtype=torch.bfloat16)}
    r._graphs_hold_outputs, r._taps_held = True, []
    return r


def _taps_read(mods, runner, rows=ROWS):
    return [b[:rows] for b in mods.drafter.aux_blocks(runner.drafter)]


def test_a_replay_hands_on_the_tensors_its_forward_wrote(mods, runner):
    bufs = runner.drafter._aux_buffers
    forward = _Forward(lambda: [mods.taps.tap_sink(b) for b in bufs])
    runner._record_decode_graph(forward, "k", None, ROWS)
    assert runner._taps_held == [(3, 3)]
    assert _taps_read(mods, runner)[0].data_ptr() == bufs[0].data_ptr()
    for _ in range(2):
        runner.req_graph.replay(key="k")
        hidden = runner._graph_outputs("k", None, ROWS)
        assert torch.equal(hidden, forward.made[0])
        for got, wrote in zip(_taps_read(mods, runner), forward.made[1:]):
            assert torch.equal(got, wrote)
    # copied nowhere
    assert not any(b.any() for b in bufs) and not runner.forward_vars["outputs"].any()
    # a step whose forward writes the buffers reads them (`run_model` resets first)
    runner.drafter.take_step_taps(None)
    bufs[2][:ROWS] = 5
    assert (_taps_read(mods, runner)[2] == 5).all()


def test_a_tap_the_forward_copies_is_read_from_its_buffer(mods, runner):
    """Its hook wrote the capture buffer inside the recording: the replay does."""
    bufs = runner.drafter._aux_buffers
    forward = _Forward(lambda: [bufs[0], *(mods.taps.tap_sink(b) for b in bufs[1:])])
    runner._record_decode_graph(forward, "k", "index_local", ROWS)
    assert runner._taps_held == [(2, 3)]
    runner._graph_outputs("k", "index_local", ROWS)
    first, second, third = _taps_read(mods, runner)
    assert first.data_ptr() == bufs[0].data_ptr()
    assert torch.equal(second, forward.made[2]) and torch.equal(third, forward.made[3])


def test_two_sizes_keep_their_own(mods, runner):
    bufs = runner.drafter._aux_buffers
    forwards = {
        n: _Forward(lambda: [mods.taps.tap_sink(b) for b in bufs], n) for n in (16, 8)
    }
    for n, forward in forwards.items():
        runner._record_decode_graph(forward, n, None, n)
    for n in (8, 16, 8):
        assert torch.equal(runner._graph_outputs(n, None, n), forwards[n].made[0])
        for got, wrote in zip(_taps_read(mods, runner, n), forwards[n].made[1:]):
            assert torch.equal(got, wrote)


def test_off_the_graph_copies_into_the_runners_buffers(mods, runner):
    runner._graphs_hold_outputs = False
    bufs, outputs = runner.drafter._aux_buffers, runner.forward_vars["outputs"]
    seen = []

    def forward():
        # the forward writes the runner's buffer itself (`forward_into`)
        seen.append(mods.taps.keeping_taps())
        outputs[:ROWS] = 3.0

    recorded = []
    runner.req_graph = types.SimpleNamespace(
        record=lambda fn, key, phase: recorded.append((fn(), key, phase))
    )
    runner._record_decode_graph(forward, "k", "p", ROWS)
    assert recorded == [(None, "k", "p")] and seen == [False]
    assert (outputs[:ROWS] == 3).all() and not outputs[ROWS:].any()
    got = runner._graph_outputs("k", "p", ROWS)
    assert got.data_ptr() == outputs.data_ptr() and got.shape == (ROWS, H)
    assert mods.drafter.aux_blocks(runner.drafter) is bufs
    assert runner._taps_held == []


@pytest.mark.parametrize(
    "switch, tr_hybrid, writes, pp, want",
    [
        ("0", False, True, 1, (False, None)),
        ("1", False, True, 1, (True, None)),
        ("1", True, True, 1, (False, "token graphs record the decode steps")),
        ("1", False, False, 1, (False, "no drafter's taps are an all-reduce's output")),
        ("1", False, None, 1, (False, "no drafter's taps are an all-reduce's output")),
        (
            "1",
            False,
            True,
            2,
            (False, "a PP stage's drafter takes taps of other stages"),
        ),
    ],
)
def test_when_the_graphs_hold_their_outputs(
    mods, monkeypatch, caplog, runner, switch, tr_hybrid, writes, pp, want
):
    monkeypatch.setenv(SWITCH, switch)
    monkeypatch.setattr(
        mods.runner, "get_pp_group", lambda: types.SimpleNamespace(world_size=pp)
    )
    if writes is None:  # no drafter at all
        del runner.drafter
    else:
        runner.drafter.target_writes_taps = writes
    with caplog.at_level(logging.INFO, logger="atom"):
        assert runner._holds_graph_outputs(tr_hybrid) is want[0]
    said = [r.getMessage() for r in caplog.records]
    if want[1] is None:
        assert said == []
    else:
        (line,), why = said, want[1]
        assert line.startswith(f"{SWITCH} declined: {why}")


@pytest.mark.parametrize("takes_rows", [False, True])
def test_the_drafter_knows_whether_the_target_took_its_buffers(
    mods, monkeypatch, takes_rows
):
    """`arm_aux_capture`: a target with ``set_aux_hidden_state_rows`` writes the
    taps itself; `keep_taps` has nothing to keep of any other."""
    d = mods.drafter
    monkeypatch.setattr(d, "_resolve_decoder_layers", lambda target: None)
    monkeypatch.setattr(d, "tap_is_resident", lambda layers, lid: True)
    monkeypatch.setattr(d, "install_aux_taps", lambda *args: None)
    monkeypatch.setattr(d, "get_pcp_world_size", lambda: 1)
    ids, bound = (4, 18, 32), []
    target = torch.nn.Module()
    if takes_rows:
        target.set_aux_hidden_state_rows = lambda ids, bufs: bound.append((ids, bufs))
    self = types.SimpleNamespace(
        _aux_capture_spec=lambda: d.AuxCaptureSpec(ids, H, lambda out, m: out),
        max_num_tokens=CAPACITY,
        device="cpu",
        dtype=torch.bfloat16,
    )
    d.Drafter.arm_aux_capture(self, target)
    assert self.target_writes_taps is takes_rows
    assert len(bound) == takes_rows
