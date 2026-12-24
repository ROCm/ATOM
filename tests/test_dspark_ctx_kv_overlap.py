# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DSPARK_CTX_KV_OVERLAP: the DSpark draft context K/V write
(`compute_draft_kv`, eager after the target forward) on a side stream beside
the step's LM head, verify and sampling, joined before the draft reads it.

The write is the same call on the same inputs with the switch on or off -- the
same kernels, so the same bytes; what the switch changes is the stream and the
order the GPU may run it in. CPU only, with stand-in streams and events that
log what each is asked to do:
  * `ModelRunner.forward` forks the write behind the forward, issues the head
    on the forward's stream meanwhile, and joins before the draft pass and
    before the step's staging slot is marked done -- on a step that reaches
    the head and on one that returns before it;
  * off, or where the write may issue a collective or a KV connector fences the
    forward's writes, or under a stream capture, it stays on the forward's
    stream, in order; a composite connector fences them only through a
    sub-connector that does (the P/D consumer with a UMBP pool does not);
  * the joins the draft pass and the context-only commit take come first;
  * the proposer and the MiniMax-M3.1 draft say when the write is
    collective-free;
  * with a draft pass that waits for the write itself
    (ATOM_DSPARK_LATE_CTX_KV_JOIN) the write posts to its gate and nothing joins
    the streams, but for a step whose pass did not run; the gate and its place in
    the pass are in `test_dspark_late_ctx_kv_join.py`.
"""

import ast
import inspect
import textwrap
import types
from contextlib import contextmanager

import pytest
import torch
from aiter_stub import atom_without_aiter

HIDDEN = 8


@pytest.fixture
def mods(monkeypatch):
    import os

    if not hasattr(os, "getuid"):  # an import on the way reads it
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            proposer=load("atom.spec_decode.dspark_proposer"),
            m3_dspark=load("atom.models.minimax_m3.dspark"),
            kv_base=load("atom.kv_transfer.disaggregation.base"),
            multi=load("atom.kv_transfer.disaggregation.multi.multi_connector"),
            offload=load("atom.kv_transfer.offload.connector"),
        )


# ---- stand-in streams -------------------------------------------------------


class _Log(list):
    def stream_now(self):
        return self.current[-1].name


class _Stream:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log.append(("wait_stream", self.name, other.name))

    def wait_event(self, event):
        self.log.append(("wait_event", self.name, event.name))


class _Event:
    count = 0

    def __init__(self, log):
        _Event.count += 1
        self.log, self.name = log, f"event{_Event.count}"

    def record(self, stream=None):
        self.log.append(("record", self.name, stream.name))


@pytest.fixture
def cuda(monkeypatch):
    """torch.cuda's stream calls as logged stand-ins: the forward's stream is
    'main', a new one 'side'; `torch.cuda.stream(s)` makes `s` current."""
    log = _Log()
    log.current = [_Stream(log, "main")]
    state = types.SimpleNamespace(capturing=False, made=[])

    def new_stream(device=None):
        s = _Stream(log, "side")
        state.made.append(s)
        return s

    @contextmanager
    def use(stream):
        log.current.append(stream)
        try:
            yield
        finally:
            log.current.pop()

    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Event(log))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: log.current[-1])
    monkeypatch.setattr(torch.cuda, "stream", use)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    state.log = log
    return state


class _Drafter:
    """A DSpark proposer as the runner sees it: logs its write and the stream
    it was issued on."""

    draft_kv_duplicates_propose = False
    gate = None  # `late_context_gate`'s

    def __init__(self, log, overlappable=True):
        self.log, self.overlappable, self.calls = log, overlappable, []

    def context_kv_overlappable(self):
        return self.overlappable

    def late_context_gate(self):
        return self.gate

    def compute_draft_kv(self, positions, hidden_states, next_token_ids):
        self.calls.append((positions, hidden_states, next_token_ids))
        self.log.append(("draft kv", self.log.stream_now()))


class _Gate:
    """A `StreamGate` as the runner sees it."""

    def __init__(self, log):
        self.log, self.issued, self.awaited = log, 4, 4

    def post(self):
        self.issued += 1
        self.log.append(("post", self.log.stream_now()))


def _runner(rm, log, drafter, *, middle_chunk=False):
    """A ModelRunner whose forward's stages only log, on the stream they run."""
    r = object.__new__(rm.ModelRunner)

    def rec(what):
        return lambda *a, **k: log.append((what, log.stream_now()))

    r.device = "cpu"
    r.drafter = drafter
    r._advance_forward_vars = lambda: None
    r._gate_staging_reuse = lambda: None
    r.prepare_model = lambda batch: (None, None, None, None, True, False)
    r._mark_staging_h2d_enqueued = lambda: None
    r.run_model = lambda input_ids, batch: (
        log.append(("forward", log.stream_now())) or torch.zeros(2, HIDDEN)
    )
    r.spec_status_deferred = False
    r._settle_target_pcp_split = lambda: None
    r._finish_pp_aux = lambda: None
    r._dp_draft_lockstep_active = lambda: False
    r._is_pure_middle_chunk = lambda batch: middle_chunk
    r._kv_after_forward = rec("kv after forward")
    r.run_lm_head = lambda batch, hidden, greedy: (
        log.append(("head", log.stream_now())) or "head out"
    )

    def postprocess(*a, **k):
        # the draft pass, which joins first (`propose_draft_token_ids`)
        r._join_draft_kv()
        log.append(("propose", log.stream_now()))
        if drafter.gate is not None:  # `_propose_with_draft`, once it ran
            drafter.gate.awaited = drafter.gate.issued
        return "done"

    r.postprocess = postprocess
    r._record_forward_vars_event = rec("forward vars done")
    r._record_kv_cache_ready = lambda batch: None
    return r


@pytest.fixture
def step(monkeypatch, mods, cuda):
    """Run one `ModelRunner.forward` with the stand-ins; returns the log."""
    rm = mods.runner
    ctx = types.SimpleNamespace(
        spec_decode_metadata=None,
        context=types.SimpleNamespace(positions=torch.arange(2)),
    )
    monkeypatch.setattr(rm, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(rm, "reset_forward_context", lambda: None)
    monkeypatch.setattr(rm, "prepare_token_constraints", lambda *a: None)
    monkeypatch.setattr(rm, "get_pp_group", lambda: types.SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        rm,
        "mark_dp_sync_point",
        lambda: cuda.log.append(("sync point", cuda.log.stream_now())),
    )
    connector = [types.SimpleNamespace()]
    monkeypatch.setattr(rm, "get_kvconnector", lambda *a, **k: connector[0])

    def run(
        *,
        overlap,
        overlappable=True,
        middle_chunk=False,
        after_forward=False,
        kv_connector=None,
        late=False,
    ):
        monkeypatch.setenv("ATOM_DSPARK_CTX_KV_OVERLAP", "1" if overlap else "0")
        if kv_connector is not None:
            connector[0] = kv_connector
        if after_forward:
            connector[0].after_forward = lambda: None
        cuda.log.clear()
        drafter = _Drafter(cuda.log, overlappable)
        if late:
            drafter.gate = _Gate(cuda.log)
        runner = _runner(rm, cuda.log, drafter, middle_chunk=middle_chunk)
        batch = types.SimpleNamespace(
            is_dummy_run=False, req_ids=[], next_token_ids=None
        )
        rm.ModelRunner.forward(runner, batch)
        return list(cuda.log), drafter, runner

    return run


def _at(log, entry):
    return log.index(entry)


# ---- 1. the fork and its joins ----------------------------------------------


def test_the_write_runs_beside_the_head_and_joins_before_the_draft(step):
    log, drafter, runner = step(overlap=True)
    fork = _at(log, ("wait_stream", "side", "main"))
    write = _at(log, ("draft kv", "side"))
    done = next(e for e in log if e[0] == "record" and e[2] == "side")
    join = _at(log, ("wait_event", "main", done[1]))
    # the side stream starts behind the forward, writes, and marks its end
    assert _at(log, ("forward", "main")) < fork < write < log.index(done) < join
    # the head is issued on the forward's stream before anything waits on the
    # write: the GPU may run them together
    assert write < _at(log, ("head", "main")) < join
    # the draft pass and the slot's done mark come after the join
    assert join < _at(log, ("propose", "main"))
    assert join < _at(log, ("forward vars done", "main"))
    # written once, joined once: the forward's own join before the slot mark
    # finds nothing pending
    assert len(drafter.calls) == 1
    assert sum(1 for e in log if e[0] == "wait_event") == 1
    assert runner._draft_kv_pending is None


def test_a_step_without_the_head_joins_before_the_slot_is_done(step):
    """A pure middle chunk returns before the head and the draft pass: the
    forward's own join stands before the slot's done mark."""
    log, _, runner = step(overlap=True, middle_chunk=True)
    done = next(e for e in log if e[0] == "record" and e[2] == "side")
    join = _at(log, ("wait_event", "main", done[1]))
    assert ("head", "main") not in log and ("propose", "main") not in log
    assert (
        _at(log, ("draft kv", "side")) < join < _at(log, ("forward vars done", "main"))
    )
    assert runner._draft_kv_pending is None


def test_the_side_stream_is_made_once(step, cuda):
    _, _, runner = step(overlap=True)
    side = runner._draft_kv_stream
    rm_forward = type(runner).forward
    batch = types.SimpleNamespace(is_dummy_run=False, req_ids=[], next_token_ids=None)
    rm_forward(runner, batch)
    assert runner._draft_kv_stream is side and len(cuda.made) == 1


@pytest.mark.parametrize(
    "why",
    ["off", "write may issue a collective", "connector fences the forward", "capture"],
)
def test_otherwise_the_write_stays_in_order_on_the_forward_stream(step, cuda, why):
    if why == "capture":
        cuda.capturing = True
    log, drafter, _ = step(
        overlap=why != "off",
        overlappable=why != "write may issue a collective",
        after_forward=why == "connector fences the forward",
    )
    assert len(drafter.calls) == 1
    assert not any(e[0] in ("wait_stream", "wait_event", "record") for e in log)
    assert (
        _at(log, ("forward", "main"))
        < _at(log, ("draft kv", "main"))
        < _at(log, ("kv after forward", "main"))
        < _at(log, ("head", "main"))
    )
    assert not cuda.made


def test_the_same_call_either_way(step):
    """On or off, the write gets the same arguments: the forward's positions,
    its hidden states and the scheduler's anchors."""
    _, off, _ = step(overlap=False)
    _, on, _ = step(overlap=True)
    assert len(off.calls) == len(on.calls) == 1
    (p0, h0, n0), (p1, h1, n1) = off.calls[0], on.calls[0]
    assert torch.equal(p0, p1) and torch.equal(h0, h1) and n0 is n1 is None


def test_the_join_waits_on_the_forking_stream_once(mods, cuda):
    rm = mods.runner
    r = object.__new__(rm.ModelRunner)
    r._join_draft_kv()  # nothing pending: nothing to wait for
    assert cuda.log == []
    main, ev = _Stream(cuda.log, "forward"), _Event(cuda.log)
    r._draft_kv_pending = (main, ev)
    r._join_draft_kv()
    r._join_draft_kv()
    assert cuda.log == [("wait_event", "forward", ev.name)]


def _first_statement(fn):
    """The first statement of `fn`'s body after its docstring, as source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    body = tree.body[0].body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return ast.unparse(body[0])


@pytest.mark.parametrize("method", ["propose_draft_token_ids", "_commit_target_step"])
def test_the_draft_pass_and_the_commit_join_first(mods, method):
    """The draft pass reads the context K/V; a context-only producer's commit
    stands behind it. Each joins before anything else."""
    fn = getattr(mods.runner.ModelRunner, method)
    assert _first_statement(fn) == "self._join_draft_kv()"


# ---- 2. who may overlap -------------------------------------------------------


@pytest.mark.parametrize(
    ("pcp", "pp", "model_says", "expected"),
    [
        (False, 1, True, True),
        (False, 1, False, False),
        (False, 1, None, False),  # a model that does not say stays in order
        (True, 1, True, False),  # a PCP split gathers the taps
        (False, 2, True, False),  # PP relays the taps
    ],
)
def test_the_proposer_overlaps_a_collective_free_write_only(
    monkeypatch, mods, pcp, pp, model_says, expected
):
    monkeypatch.setattr(mods.proposer, "pcp_is_enabled", lambda: pcp)
    model = types.SimpleNamespace()
    if model_says is not None:
        model.context_kv_collective_free = model_says
    me = types.SimpleNamespace(
        config=types.SimpleNamespace(pipeline_parallel_size=pp), model=model
    )
    assert mods.proposer.DSparkProposer.context_kv_overlappable(me) is expected


@pytest.mark.parametrize(
    ("fc_tp", "tp", "expected"),
    [(False, 1, True), (False, 4, True), (True, 1, True), (True, 4, False)],
)
def test_the_m31_draft_write_is_collective_free_but_for_a_column_parallel_fc(
    monkeypatch, mods, fc_tp, tp, expected
):
    ds = mods.m3_dspark
    monkeypatch.setattr(ds, "get_tensor_model_parallel_world_size", lambda: tp)
    me = types.SimpleNamespace(fc_column_parallel=fc_tp)
    assert ds.MiniMaxM3DSpark.context_kv_collective_free.fget(me) is expected


# ---- 3. which connectors fence the forward ------------------------------------


def _multi(mods, *subs):
    """A worker-side `MultiConnector` over ``subs``, without building them."""
    multi = object.__new__(mods.multi.MultiConnector)
    multi._connectors = list(subs)
    return multi


def _offload(mods, *, impl_hook):
    """The LMCache offload shell over an impl with or without the hook."""
    shell = object.__new__(mods.offload.LMCacheOffloadConnector)
    impl = types.SimpleNamespace()
    if impl_hook:
        impl.after_forward = lambda: None
    shell._impl = impl
    return shell


def _hooked():
    return types.SimpleNamespace(after_forward=lambda: None)


@pytest.mark.parametrize(
    ("make", "fences"),
    [
        (lambda m: None, False),  # no connector
        (lambda m: types.SimpleNamespace(), False),  # moriio, umbp_pool: no hook
        (lambda m: _hooked(), True),  # a connector with its own hook
        (lambda m: _offload(m, impl_hook=False), False),
        (lambda m: _offload(m, impl_hook=True), True),  # lmcache_mp
        (lambda m: _multi(m), False),
        # the P/D consumer with a UMBP pool: moriio + umbp_pool
        (lambda m: _multi(m, types.SimpleNamespace(), types.SimpleNamespace()), False),
        # the P/D producer with an LMCache tier: moriio + lmcache_offload
        (
            lambda m: _multi(m, types.SimpleNamespace(), _offload(m, impl_hook=True)),
            True,
        ),
        (lambda m: _multi(m, _offload(m, impl_hook=False)), False),
        (lambda m: _multi(m, _multi(m, _hooked())), True),  # nested
    ],
)
def test_a_connector_fences_the_forward_only_where_its_hook_does_work(
    mods, make, fences
):
    assert mods.kv_base.connector_runs_after_forward(make(mods)) is fences


@pytest.mark.parametrize("fences", [False, True])
def test_a_composite_connector_overlaps_unless_a_sub_connector_fences(
    step, mods, cuda, fences
):
    """The D of a P/D deployment with a UMBP pool runs a composite connector
    (moriio + umbp_pool) whose `after_forward` passes the hook on to none: the
    write still forks. One whose sub-connector saves after the forward keeps it
    on the forward's stream, ahead of that save."""
    sub = _offload(mods, impl_hook=fences)
    log, drafter, _ = step(
        overlap=True, kv_connector=_multi(mods, types.SimpleNamespace(), sub)
    )
    assert len(drafter.calls) == 1
    if fences:
        assert not any(e[0] in ("wait_stream", "wait_event", "record") for e in log)
        assert _at(log, ("draft kv", "main")) < _at(log, ("kv after forward", "main"))
        assert not cuda.made
    else:
        write = _at(log, ("draft kv", "side"))
        assert write < _at(log, ("head", "main"))
        done = next(e for e in log if e[0] == "record" and e[2] == "side")
        assert _at(log, ("wait_event", "main", done[1])) < _at(log, ("propose", "main"))


# ---- 4. a draft pass that waits for the write itself ----------------------------


def test_a_late_join_leaves_the_order_to_the_draft_pass(step):
    """The write posts behind itself on the side stream, is launched before the
    pass that waits for it, and no event holds the forward's stream back."""
    log, drafter, runner = step(overlap=True, late=True)
    fork = _at(log, ("wait_stream", "side", "main"))
    write, post = _at(log, ("draft kv", "side")), _at(log, ("post", "side"))
    assert _at(log, ("forward", "main")) < fork < write < post
    assert post < _at(log, ("head", "main")) < _at(log, ("propose", "main"))
    assert not any(e[0] == "wait_event" for e in log)
    assert len(drafter.calls) == 1 and drafter.gate.issued == 5
    assert runner._draft_kv_late is None
    # the same steps otherwise
    on_time, _, _ = step(overlap=True)
    names = [e[0] for e in on_time if e[0] != "wait_event"]
    assert [e[0] for e in log if e[0] != "post"] == names


def test_a_write_no_pass_waited_for_is_joined_by_its_event(step):
    """A step that ends before the draft pass: the slot's done mark still stands
    behind the write, which read that slot."""
    log, _, runner = step(overlap=True, late=True, middle_chunk=True)
    done = next(e for e in log if e[0] == "record" and e[2] == "side")
    join = _at(log, ("wait_event", "main", done[1]))
    assert ("propose", "main") not in log
    assert _at(log, ("post", "side")) < join < _at(log, ("forward vars done", "main"))
    assert runner._draft_kv_late is None


def test_a_write_in_order_posts_nothing(step):
    log, drafter, _ = step(overlap=False, late=True)
    assert ("draft kv", "main") in log and drafter.gate.issued == 4
    assert not any(e[0] in ("post", "wait_event") for e in log)
