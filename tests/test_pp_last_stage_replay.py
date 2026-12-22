# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU replay of a PP2 P/D producer over the NCCL stage boundary: the real head
step (`PPEngineCoreProc._pp_head_step`), the real downstream loop
(`_downstream_busy_loop`) and the real last-stage `postprocess`,
`_defer_pp_last_output` and `pp_collect_output`, against a model of what they
drive: two GPUs whose streams run their ops in order, NCCL point-to-point
(the receive's stream waits on the caller's stream first, as
ProcessGroupNCCL's `syncStream` does; a send and its receive complete
together), the gloo object hand-off (the sender's commit waits for the
receiver's receive), the forward_vars ring (a slot per stage, reused once its
last forward's event has completed), a persistent sampled-ids buffer, and the
forked draft context K/V write.

Each run is one random interleaving of the hosts and the device ops (a seed
picks the next among whatever can run). It must finish -- no deadlock, at the
stage count in flight and at twice it -- with every completion in FIFO order
carrying the ids its own step sampled, no staging slot rewritten before its
upload ran, no received hidden state overwritten before its model read it,
and never more than one older forward uncollected when the last stage starts
a forward."""

import queue
import random
import threading
from collections import deque
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = None  # bound by `_engine_modules` for the whole file
pp_core_module = None

SLOTS = 2  # the forward_vars ring at PP2


@pytest.fixture(scope="module", autouse=True)
def _engine_modules():
    """The real runner and PP engine core; AITER stood in for on a CPU job."""
    global runner_module, pp_core_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        pp_core_module = load("atom.model_engine.pp_engine_core")
        yield


# -- the cooperative scheduler -------------------------------------------------


class Deadlock(AssertionError):
    pass


class _Aborted(BaseException):
    """Unwinds an actor thread once the run is over (not an `Exception`: the
    loops under test log and swallow those)."""


class Sim:
    """One actor (a host thread) runs at a time; one that blocks names what it
    waits for. Between turns the scheduler picks, by the seed, any actor that
    can go on or any device op that can run."""

    def __init__(self, seed, max_steps=60_000):
        self.rng = random.Random(seed)
        self.cv = threading.Condition()
        self.turn = None
        self.actors = {}
        self.streams = []
        self.aborted = False
        self.max_steps = max_steps
        self.problems = []

    # actors ---------------------------------------------------------------

    def actor(self, name, body):
        state = SimpleNamespace(name=name, waits=None, what="start", done=False)
        state.error = None

        def run():
            try:
                with self.cv:
                    while self.turn != name and not self.aborted:
                        self.cv.wait()
                if not self.aborted:
                    body()
            except _Aborted:
                pass
            except BaseException as error:  # noqa: BLE001 - reported by `run`
                state.error = error
            finally:
                with self.cv:
                    state.done = True
                    if self.turn == name:
                        self.turn = None
                    self.cv.notify_all()

        state.thread = threading.Thread(target=run, name=name, daemon=True)
        self.actors[name] = state
        state.thread.start()

    def block_until(self, ready, what):
        """Called by the running actor: give the turn back until `ready()`."""
        name = threading.current_thread().name
        state = self.actors[name]
        with self.cv:
            state.waits, state.what = ready, what
            self.turn = None
            self.cv.notify_all()
            while self.turn != name:
                if self.aborted:
                    raise _Aborted
                self.cv.wait()
            state.waits = None

    def pause(self, what="poll"):
        """A poll that timed out: anything may have run meanwhile, or nothing."""
        self.block_until(lambda: True, what)

    def check(self, ok, problem):
        if not ok:
            self.problems.append(problem)

    # the run -------------------------------------------------------------

    def run(self):
        try:
            for _ in range(self.max_steps):
                with self.cv:
                    while self.turn is not None:
                        self.cv.wait()
                    for state in self.actors.values():
                        if state.error is not None:
                            raise state.error
                    if self.problems:
                        raise AssertionError(self.problems[0])
                    if all(state.done for state in self.actors.values()):
                        return
                    actors = [
                        state
                        for state in self.actors.values()
                        if not state.done and (state.waits is None or state.waits())
                    ]
                    ops = [op for stream in self.streams for op in stream.runnable()]
                    if not actors and not ops:
                        raise Deadlock(self._dump())
                    choice = self.rng.choice(actors + ops)
                    if isinstance(choice, _Op):
                        choice.run()
                        continue
                    self.turn = choice.name
                    self.cv.notify_all()
            raise Deadlock(f"no end after {self.max_steps} steps\n{self._dump()}")
        finally:
            with self.cv:
                self.aborted = True
                self.cv.notify_all()
            for state in self.actors.values():
                state.thread.join(timeout=5)

    def _dump(self):
        lines = [f"{s.name}: waits for {s.what}" for s in self.actors.values()]
        for stream in self.streams:
            head = stream.ops[0].name if stream.ops else "-"
            lines.append(f"{stream.name}: next {head} ({len(stream.ops)} queued)")
        return "\n".join(lines)


class _Op:
    # A point-to-point op runs only with its other end (`peer`), once posted.
    p2p = False
    peer = None

    def __init__(self, stream, name, deps=(), effect=None):
        self.stream, self.name, self.deps, self.effect = stream, name, deps, effect
        self.done = False

    def ready(self):
        return (
            self.stream.ops
            and self.stream.ops[0] is self
            and all(dep.done for dep in self.deps)
        )

    def run(self):
        for op in (self, self.peer) if self.peer is not None else (self,):
            op.stream.ops.popleft()
            if op.effect is not None:
                op.effect()
            op.done = True


class Stream:
    """A device stream: its ops run in order, each once its deps are done."""

    def __init__(self, sim, name):
        self.sim, self.name, self.ops = sim, name, deque()
        sim.streams.append(self)

    def op(self, name, effect=None, deps=()):
        op = _Op(self, name, tuple(deps), effect)
        self.ops.append(op)
        return op

    def record(self, name="event"):
        return self.op(name)

    def wait_event(self, event):
        self.op(f"wait {event.name}", deps=(event,))

    def runnable(self):
        if not self.ops:
            return []
        op = self.ops[0]
        if not op.ready():
            return []
        if op.p2p and (op.peer is None or not op.peer.ready()):
            return []
        return [op]


def post_send(stream, key, value_of):
    """An NCCL send, queued behind its stream; it completes with its receive
    and hands over what `value_of` reads then."""
    send = stream.op(f"send {key}")
    send.p2p = True
    send.effect = lambda: send.land(value_of())
    return send


def post_recv(stream, send, land):
    """The NCCL receive matching `send`; `land` takes the payload."""
    recv = stream.op(f"recv {send.name[5:]}")
    recv.p2p = True
    send.land = land
    send.peer, recv.peer = recv, send
    return recv


# -- the model of the two stages -------------------------------------------


def _hidden(n):
    return ("hidden", n)


def _ids(n, rows):
    return [1000 * n + row for row in range(rows)]


class Link:
    """What crosses from stage 0 to the last stage outside ZMQ: the gloo
    objects of the NCCL boundary, and the NCCL sends awaiting a receive."""

    def __init__(self):
        self.objects = {}
        self.sends = {}


class Stage0Runner:
    """Stage 0's `ModelRunner.forward` over the NCCL boundary: gate on its
    ring slot, stage, model, commit the previous send, send this one."""

    def __init__(self, sim, link):
        self.sim, self.link = sim, link
        self.head = None
        self.max_in_flight = 0
        self.compute = Stream(sim, "s0.compute")
        self.nccl = Stream(sim, "s0.nccl")
        self.slot_events = [None] * SLOTS
        self.staged = [None] * SLOTS
        self.slot = -1
        self.graph_out = {}
        self.send_buf = {}
        self.pending = None

    def forward(self, batch):
        n = batch.n
        # This batch joins the head's in-flight FIFO once its forward returns.
        self.max_in_flight = max(self.max_in_flight, len(self.head._in_flight) + 1)
        self.slot = slot = (self.slot + 1) % SLOTS
        event = self.slot_events[slot]
        if event is not None:
            self.sim.block_until(lambda: event.done, f"s0 slot {slot} for {n}")
        self.staged[slot] = n
        self.compute.op(
            f"s0 h2d {n}",
            lambda: self.sim.check(
                self.staged[slot] == n, f"s0 slot {slot} restaged before h2d {n}"
            ),
        )
        self.compute.op(f"s0 model {n}", lambda: self.graph_out.update(v=_hidden(n)))
        self._commit()
        # async_send_intermediate_tensors: the gloo object, the copy into the
        # resident send buffer, then the NCCL send behind this stream.
        obj = SimpleNamespace(n=n, received=False)
        self.link.objects[n] = obj

        def copy_out():
            self.sim.check(
                self.graph_out.get("v") == _hidden(n), f"s0 graph output lost {n}"
            )
            self.send_buf["v"] = self.graph_out["v"]

        self.compute.op(f"s0 copy {n}", copy_out)
        self.nccl.wait_event(self.compute.record(f"s0 sync {n}"))
        send = post_send(self.nccl, n, lambda: self.send_buf.get("v"))
        self.link.sends[n] = send
        self.pending = (n, obj, send)
        self.slot_events[slot] = self.compute.record(f"s0 slot {slot} done {n}")

    def _commit(self):
        """commit_pp_send_work: the gloo works on the host, the NCCL one on
        the stream."""
        if self.pending is None:
            return
        n, obj, send = self.pending
        self.pending = None
        self.sim.block_until(lambda: obj.received, f"s0 gloo commit {n}")
        self.compute.wait_event(send)

    def flush_pp_send(self):
        self._commit()
        return True


class LastRunner:
    """The last stage's `ModelRunner.forward` over the NCCL boundary, around
    the real `postprocess` (and, through it, `_defer_pp_last_output` or
    `prepare_sampled_ids`, `_commit_target_step`, `_join_draft_kv`)."""

    def __init__(self, sim, link, drafter, rows):
        self.sim, self.link, self.rows = sim, link, rows
        self.compute = Stream(sim, "last.compute")
        self.nccl = Stream(sim, "last.nccl")
        self.side = Stream(sim, "last.side")
        self.slot_events = [None] * SLOTS
        self.staged = [None] * SLOTS
        self.slot = -1
        self.recv_buf = {}
        self.graph_out = {}
        self.ids_buf = {}
        self.max_uncollected = 0
        # Launches that began while an uncollected output's ids were still on
        # the device: the overlap the deferral is for.
        self.overlapped = 0
        self.deferred = 0
        self.context = None
        runner = SimpleNamespace(
            tokenID_processor=SimpleNamespace(
                is_deferred_out=False,
                prev_batch=None,
                zero_spec_counts=torch.zeros(64, dtype=torch.int32),
            ),
            forward_done_event=SimEvent(self),
            attn_metadata_builder=SimpleNamespace(
                commit_speculative_state=lambda md, rows: self.compute.op("commit")
            ),
            propose_draft_token_ids=mock.Mock(side_effect=AssertionError("proposed")),
            _served=None,
            _settle_outputs=None,
            _tp_seeded=None,
            structured_output=None,
            _pp_last_async_out=False,
            _pp_pending_out=[],
            sampler=self._sample,
        )
        runner.tokenID_processor.prepare_sampled_ids = MethodType(
            runner_module.tokenIDProcessor.prepare_sampled_ids,
            runner.tokenID_processor,
        )
        if drafter:
            runner.drafter = SimpleNamespace(
                lossless=None,
                context_kv_only=True,
                verify_scheduler=None,
                prepare_inputs=lambda bs: torch.arange(bs),
            )
        for name in (
            "_defer_pp_last_output",
            "_commit_target_step",
            "_draft_or_commit",
            "_join_draft_kv",
            "set_pp_async_out",
            "pp_collect_output",
        ):
            setattr(
                runner,
                name,
                MethodType(getattr(runner_module.ModelRunner, name), runner),
            )
        self.runner = runner

    def _sample(self, *args, **kwargs):
        n = self.context.n
        self.compute.op(
            f"sample {n}", lambda: self.ids_buf.update(v=_ids(n, self.rows))
        )
        return SimIds(self, n)

    def forward(self, batch):
        n = batch.n
        # The loop collects a batch right after launching the next one.
        uncollected = self.runner._pp_pending_out
        self.max_uncollected = max(self.max_uncollected, len(uncollected))
        self.overlapped += any(not done.marker.done for _, _, done, _ in uncollected)
        self.slot = slot = (self.slot + 1) % SLOTS
        event = self.slot_events[slot]
        if event is not None:
            self.sim.block_until(lambda: event.done, f"last slot {slot} for {n}")
        self.staged[slot] = n
        self.compute.op(
            f"last h2d {n}",
            lambda: self.sim.check(
                self.staged[slot] == n, f"last slot {slot} restaged before h2d {n}"
            ),
        )
        # recv_intermediate_tensors: the gloo object (host), then the NCCL
        # receive into the resident buffer, which the stream waits for.
        self.sim.block_until(lambda: n in self.link.objects, f"last gloo recv {n}")
        self.link.objects.pop(n).received = True
        self.nccl.wait_event(self.compute.record(f"last sync {n}"))
        recv = post_recv(
            self.nccl, self.link.sends.pop(n), lambda v: self.recv_buf.update(v=v)
        )
        self.compute.wait_event(recv)

        def model():
            self.sim.check(
                self.recv_buf.get("v") == _hidden(n), f"received hidden of {n} lost"
            )
            self.graph_out["v"] = ("out", n)

        self.compute.op(f"last model {n}", model)
        hidden = None
        if hasattr(self.runner, "drafter"):
            # `_compute_draft_kv`: forked onto a side stream, joined later.
            self.side.wait_event(self.compute.record(f"fork {n}"))
            self.side.op(
                f"draft kv {n}",
                lambda: self.sim.check(
                    self.graph_out.get("v") == ("out", n), f"draft kv read lost {n}"
                ),
            )
            self.runner._draft_kv_pending = (self.compute, self.side.record("kv done"))
            hidden = torch.zeros(self.rows, 4)
        if not batch.produces_output():
            # A pure middle chunk returns before `postprocess`.
            self.runner._join_draft_kv()
            self.slot_events[slot] = self.compute.record(f"last slot {slot} done {n}")
            return runner_module.ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            )
        self.context = SimpleNamespace(
            n=n,
            spec_decode_metadata=None,
            attn_metadata=SimpleNamespace(),
        )
        out = runner_module.ModelRunner.postprocess(
            self.runner,
            batch,
            torch.zeros(self.rows),
            None,
            None,
            True,
            runner_module.LmHeadOutput(None, torch.zeros(self.rows, 8)),
            hidden_states=hidden,
        )
        self.deferred += out == runner_module.PP_OUTPUT_PENDING
        # The end of `forward`: join the draft write, mark the slot done.
        self.runner._join_draft_kv()
        self.slot_events[slot] = self.compute.record(f"last slot {slot} done {n}")
        return out


class SimEvent:
    """`torch.cuda.Event` on the last stage's compute stream."""

    def __init__(self, last):
        self.last, self.marker = last, None

    def record(self, stream=None):
        self.marker = self.last.compute.record("ids event")

    def synchronize(self):
        marker = self.marker
        self.last.sim.block_until(lambda: marker.done, f"ids of {marker.name}")


class SimHost:
    """A pinned host tensor a D2H copy lands in."""

    def __init__(self, sim):
        self.sim, self.values, self.landed = sim, None, False

    def tolist(self):
        self.sim.check(self.landed, "sampled ids read before their copy landed")
        return list(self.values)


class SimIds:
    """The sampled ids: a view of the persistent device buffer."""

    def __init__(self, last, n):
        self.last, self.n = last, n

    def to(self, device, non_blocking=False):
        host = SimHost(self.last.sim)
        n = self.n

        def land():
            self.last.sim.check(
                self.last.ids_buf.get("v") == _ids(n, self.last.rows),
                f"ids of {n} overwritten before their copy",
            )
            host.values, host.landed = list(self.last.ids_buf["v"]), True

        op = self.last.compute.op(f"d2h {n}", land)
        if not non_blocking:
            self.last.sim.block_until(lambda: op.done, f"d2h {n}")
        return host

    def tolist(self):
        return self.to("cpu").tolist()

    def view(self, *shape):
        # A device gather reads it (the drafter's next ids); a context-only
        # drafter never reads them.
        return torch.zeros(*shape, dtype=torch.int64)


# -- the engine loops -----------------------------------------------------------


class _Channel:
    """A ZMQ socket's queue. Every receive, a zero timeout's too, takes some
    time, in which anything may run; one with a timeout may also wait."""

    def __init__(self, sim):
        self.sim, self.items = sim, deque()

    def put(self, item):
        self.items.append(item)

    def get(self, timeout_ms):
        self.sim.pause("poll")
        if not self.items and timeout_ms:
            self.sim.pause("poll timeout")
        return self.items.popleft() if self.items else None


def _batch(n, rows, output=True):
    return SimpleNamespace(
        n=n,
        req_ids=[10 * n + row for row in range(rows)],
        connector_meta_output=None,
        produces_output=lambda: output,
        pp_completion_ack=not output,
        trace_seq=n,
        total_seqs_num=rows,
        is_mixed=False,
        is_dummy_run=False,
        temperatures=np.zeros(rows, np.float32),
        return_logprobs=[False] * rows,
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
    )


def _head(sim, batches, max_inflight, stage0, metadata, completions):
    PPEngineCoreProc = pp_core_module.PPEngineCoreProc
    todo = deque(batches)
    reports = []
    scheduler = mock.MagicMock()
    scheduler.take_rejected.return_value = None

    def schedule():
        if not todo:
            return None
        batch = todo.popleft()
        return batch, {rid: object() for rid in batch.req_ids}

    def postprocess(seqs, fwd_out, stream_output_queue, batch):
        reports.append((batch.n, list(fwd_out.req_ids), list(fwd_out.token_ids)))
        return []

    scheduler.schedule.side_effect = schedule
    scheduler.postprocess.side_effect = postprocess
    head = SimpleNamespace(
        _in_flight=deque(),
        _asks_in_wait=False,
        _defer_prefix_hash=False,
        _pending_prefix_hash=deque(),
        pp_max_inflight=max_inflight,
        _stages_push_load_terminals=False,
        kv_transfer_enabled=False,
        scheduler=scheduler,
        output_queue=mock.MagicMock(),
        stream_output_queue=queue.Queue(),
        _advance_idle_kv_transfer=lambda dispatch_new=True: None,
        _poll_kv_transfer_progress=lambda: None,
        _poll_dynamic_chunking_calibration=lambda: None,
    )
    for name in (
        "_collect_pp_completions",
        "_queue_or_flush_prefill_hashes",
        "_flush_pending_prefix_hashes",
        "_dispatch_connector_only_batch",
    ):
        setattr(head, name, MethodType(getattr(PPEngineCoreProc, name), head))

    def call_func(name, *args, wait_out=False):
        # The RPC's round trip: anything may run meanwhile.
        sim.pause(f"rpc {name}")
        return getattr(stage0, name)(*args)

    head.runner_mgr = SimpleNamespace(call_func=call_func)
    head.pp_transport = SimpleNamespace(
        send_metadata=metadata.put,
        recv_completion=lambda timeout_ms: completions.get(timeout_ms),
    )
    expected = sum(1 for b in batches if b.produces_output())

    def body():
        while len(reports) < expected or head._in_flight:
            PPEngineCoreProc._pp_head_step(head)
        sim.stopping = True

    return head, reports, body


def _last_stage(sim, last, async_out, metadata, completions):
    PPEngineCoreProc = pp_core_module.PPEngineCoreProc
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.pp_loop_metrics = pp_core_module.PPLoopMetrics(1)
    proc.is_last = True
    proc.pp_last_async_out = async_out
    proc.kv_transfer_enabled = False
    proc._is_rl_weights_offloaded = False
    proc.scheduler = mock.MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = mock.MagicMock()
    proc.utility_queue = mock.MagicMock()
    proc._is_engine_held = lambda: False
    proc.pull_and_process_input_queue = lambda: sim.stopping
    proc.pp_transport = SimpleNamespace(
        recv_metadata=lambda timeout_ms: metadata.get(timeout_ms),
        send_completion=lambda ids, out=None: completions.put((list(ids), out)),
    )

    def call_func(name, *args, wait_out=False):
        sim.pause(f"rpc {name}")
        if name == "forward":
            return last.forward(*args)
        if name == "flush_pp_send":
            return True
        return getattr(last.runner, name)(*args)

    proc.runner_mgr = SimpleNamespace(call_func=call_func)
    return proc._downstream_busy_loop


def replay(
    monkeypatch,
    seed,
    *,
    max_inflight,
    async_out,
    drafter,
    batches=10,
    rows=2,
    chunks=True,
):
    sim = Sim(seed)
    sim.stopping = False
    link = Link()
    stage0 = Stage0Runner(sim, link)
    last = LastRunner(sim, link, drafter, rows)
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: last.context)
    monkeypatch.setattr(
        runner_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(runner_module, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(runner_module.torch.cuda, "Event", lambda: SimEvent(last))
    metadata, completions = _Channel(sim), _Channel(sim)
    # Every third batch a middle chunk (acked, no output), unless `chunks` is off.
    plan = [_batch(n, rows, output=not chunks or n % 3 != 1) for n in range(batches)]
    head, reports, head_body = _head(
        sim, plan, max_inflight, stage0, metadata, completions
    )
    stage0.head = head
    sim.actor("head", head_body)
    sim.actor("last", _last_stage(sim, last, async_out, metadata, completions))
    sim.run()
    return plan, reports, last, stage0


@pytest.mark.parametrize("drafter", [False, True], ids=["no-drafter", "dspark-ctx"])
@pytest.mark.parametrize("async_out", [False, True], ids=["sync", "deferred"])
@pytest.mark.parametrize("max_inflight", [2, 4])
@pytest.mark.parametrize("seed", range(12))
def test_the_nccl_pipeline_completes_in_order_with_its_own_ids(
    monkeypatch, seed, max_inflight, async_out, drafter
):
    plan, reports, last, stage0 = replay(
        monkeypatch,
        seed,
        max_inflight=max_inflight,
        async_out=async_out,
        drafter=drafter,
    )
    outputs = [b for b in plan if b.produces_output()]
    assert [n for n, _, _ in reports] == [b.n for b in outputs]
    for (n, req_ids, token_ids), batch in zip(reports, outputs):
        assert req_ids == batch.req_ids
        assert token_ids == [(tid,) for tid in _ids(n, len(batch.req_ids))]
    # The ring's two slots hold: at most one older forward is uncollected.
    assert last.max_uncollected <= (1 if async_out else 0)
    # Deferred, every output went through the collect; synchronous, none.
    assert last.deferred == (len(outputs) if async_out else 0)
    assert last.runner._pp_pending_out == []
    assert stage0.max_in_flight <= max_inflight


@pytest.mark.parametrize("max_inflight", [2, 4])
def test_the_replays_reach_the_overlap_and_the_in_flight_cap(monkeypatch, max_inflight):
    """Over the seeds above, the deferring last stage launches while an older
    output's ids are still on the device, and the head fills its cap: the
    interleavings the checks are meant for do occur."""
    overlapped = filled = 0
    for seed in range(12):
        with monkeypatch.context() as patch:
            _, _, last, stage0 = replay(
                patch, seed, max_inflight=max_inflight, async_out=True, drafter=True
            )
        overlapped += last.overlapped > 0
        filled += stage0.max_in_flight == max_inflight
    assert overlapped and filled


def _receives_out_of_stream_order(async_out, seeds):
    """Replays, without middle chunks, whose last-stage NCCL receive does not
    wait on its caller's stream; the messages of those that failed."""
    failures = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Stream, "wait_event", _skip_the_receive_sync)
        for seed in seeds:
            try:
                replay(
                    patch,
                    seed,
                    max_inflight=4,
                    async_out=async_out,
                    drafter=False,
                    chunks=False,
                )
            except AssertionError as error:
                failures.append(str(error))
    return failures


def _skip_the_receive_sync(self, event):
    if self.name == "last.nccl":
        return
    self.op(f"wait {event.name}", deps=(event,))


def test_the_deferral_leans_on_the_receive_waiting_for_the_stream():
    """The replay's own check, and what the deferral relies on: were the NCCL
    receive not to wait on the caller's stream, the next batch's receive
    could land in the resident buffer while a deferred forward still reads
    it. A synchronous output never leaves a forward in flight then (a middle
    chunk, which returns before `postprocess`, always has: it leans on the
    same ordering today)."""
    assert _receives_out_of_stream_order(False, range(20)) == []
    failures = _receives_out_of_stream_order(True, range(20))
    assert failures and all("received hidden of" in f for f in failures)


def test_the_scheduler_reports_a_deadlock():
    sim = Sim(0)
    flags = {"a": False, "b": False}

    def waits_for(mine, other):
        def body():
            sim.block_until(lambda: flags[other], f"{mine} waits for {other}")
            flags[mine] = True

        return body

    sim.actor("a", waits_for("a", "b"))
    sim.actor("b", waits_for("b", "a"))
    with pytest.raises(Deadlock, match="a waits for b"):
        sim.run()
