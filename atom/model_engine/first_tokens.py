# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D producer's pass that finishes prompts replies at its launch
(`ATOM_DSPARK_PD_REPLY_AT_LAUNCH`).

A pass of middle chunks already does: the engine schedules and prepares the
next pass while the device runs this one. A pass that finishes a prompt waited
for the sampled ids instead, so everything the engine does between two passes
ran on an idle device. All the engine needs those ids for is their value: a
producer's request asks for one token, so that it ends with this pass is known
when the pass is built.

The pass is told (`ScheduledBatch.first_tokens_tag`, `HeldFirstTokens.offer`)
and its reply carries `TOKEN_LATER` in place of every id. `Scheduler.postprocess`
runs on that reply unchanged: the request leaves ``running``, its blocks and
state slot wait for the decode instance as those of any finished prompt.
What it hands out for such a request is held back (`HeldFirstTokens.hold`) until
the ids follow in a message of their own (`FirstTokens`, sent by
`FirstTokenSender`), is given them on the thread that receives the message, and
leaves (`HeldFirstTokens.arrived`). So the engine's thread, which may stand in a
DP collective or in ``schedule``, delays no token, and nothing of the scheduler
is touched from another thread.

Every tagged reply has exactly one message, in the passes' order; which of the
two is there first does not matter. The decode instance learns of the source
blocks from the held output, so it cannot ask for them any earlier than before.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from atom.utils import envs, tracepoints

logger = logging.getLogger("atom")

# What stands in a reply, and in a held request, for an id still on the device.
# No vocabulary has it, so it matches no stop token.
TOKEN_LATER = -1


@dataclass
class FirstTokens:
    """The sampled ids of the pass tagged ``tag``, one a request it ran."""

    tag: int
    tokens: dict[int, int]
    sent_at: float


class FirstTokenSender:
    """The worker's side: sends a pass's ids as soon as the host has them.

    The runner queues a pass whose ids are on their way to the host (`put`).
    They leave on this object's thread, which looks every `POLL_S` whether they
    have landed, or on the runner's own thread just before it launches the next
    pass (`deliver`): from there on it holds the GIL most of the time, and the
    thread would wait for it up to a switch interval. So no pass is launched
    with the last one's ids unsent, and at most one pass's are ever out.

    Looked at, not waited on: a blocking wait here could hold up the thread
    that issues the next forward (as in `UmbpPoolMemory._report_progress`).
    """

    POLL_S = 0.0005
    LOG_EVERY = 200

    def __init__(self, send: Callable[[FirstTokens], None]):
        self._send = send
        self._pending: deque = deque()
        self._lock = threading.Lock()
        self._work = threading.Event()
        self._thread: threading.Thread | None = None
        self._stopping = False
        # What ended the thread; the worker's RPC loop raises it.
        self.error: BaseException | None = None
        self._sent = self._before_launch = 0
        self._waited = self._longest = 0.0

    def put(self, tag: int, landed, collect: Callable) -> None:
        """Runner thread: once the device event ``landed`` has fired,
        ``collect()`` returns the pass's `ScheduledBatchOutput`."""
        self._pending.append((tag, landed, collect))
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="first-tokens", daemon=True
            )
            self._thread.start()
        self._work.set()

    def deliver(self) -> None:
        """Runner thread, about to launch: send what is still here."""
        if not self._pending:
            return
        started = time.perf_counter()
        with self._lock:
            while self._pending:
                self._pending[0][1].synchronize()
                self._send_oldest()
                self._before_launch += 1
        waited = time.perf_counter() - started
        self._waited += waited
        self._longest = max(self._longest, waited)

    def stop(self) -> None:
        """No device event is looked at from here on. Only a flag: it may run
        in a signal handler that interrupted a call above."""
        self._stopping = True

    def _run(self) -> None:
        try:
            while not self._stopping:
                if not self._pending:
                    self._work.clear()
                    if not self._pending:
                        self._work.wait()
                    continue
                with self._lock:
                    if self._pending and self._pending[0][1].query():
                        self._send_oldest()
                        continue
                time.sleep(self.POLL_S)
        except BaseException as exc:  # the RPC loop raises it
            logger.exception("first tokens could not be sent")
            self.error = exc

    def _send_oldest(self) -> None:
        tag, _, collect = self._pending[0]
        out = collect()
        self._send(
            FirstTokens(
                tag,
                {r: ids[0] for r, ids in zip(out.req_ids, out.token_ids, strict=True)},
                time.monotonic(),
            )
        )
        self._pending.popleft()
        self._sent += 1
        if self._sent % self.LOG_EVERY == 0:
            logger.info(
                "[FIRST-TOKENS] sent for %d passes, %d of them just before the next "
                "launch, which waited %.2f ms on average for that, %.1f at most",
                self.LOG_EVERY,
                self._before_launch,
                1e3 * self._waited / max(1, self._before_launch),
                1e3 * self._longest,
            )
            self._before_launch = 0
            self._waited = self._longest = 0.0


@dataclass
class _Held:
    """One pass's finished prompts, their outputs waiting for the ids."""

    at: float
    size: int  # the pass's rows, in `HeldFirstTokens.SIZE_ROWS`, rounded up
    seqs: list = field(default_factory=list)
    outputs: dict = field(default_factory=dict)  # request id -> RequestOutput


class HeldFirstTokens:
    """The engine's side, see the module doc. ``emit(streams, finished)`` hands
    a pass's outputs to the front end, from whichever thread completes it.

    Also says when to schedule the next pass (`schedule_at`). At once would do
    for the device, but a request that arrives, or a copy that lands, while the
    pass runs would then wait for the pass after the next, a whole pass later
    than it does today. So the engine waits until ``lead_s`` before the end it
    expects: the shortest of the last passes of this size, counted from their
    replies to their ids.
    """

    LOG_INTERVAL_S = 10.0
    SIZE_ROWS = 2048
    KEPT_SPANS = 8
    MIN_SPANS = 4

    def __init__(
        self,
        emit: Callable[[list, list], None],
        *,
        eos_token_id: int,
        stop_token_ids=(),
        lead_s: float = 0.0,
        label: str = "",
    ):
        self._emit = emit
        self._eos_token_id = eos_token_id
        self._stop_token_ids = stop_token_ids
        self._lead_s = lead_s
        self._label = label
        self._tag = 0
        # Guards what follows: the engine's thread holds, the thread that
        # receives the workers' messages completes.
        self._changed = threading.Condition()
        self._held: dict[int, _Held] = {}
        self._early: dict[int, FirstTokens] = {}  # ids ahead of their reply
        self._spans: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.KEPT_SPANS)
        )
        self._last: _Held | None = None
        self._last_log = time.monotonic()
        self._reset()

    def _reset(self) -> None:
        self.offered = self.passes = self.prompts = 0
        self.waits = self.waits_cut = 0
        self.wait_s = self.span_s = self.emit_s = self.max_emit_s = 0.0

    # -- the engine's thread ---------------------------------------------------

    def offer(self, batch, seqs) -> None:
        """Let the pass ``batch`` reply at its launch, if every prompt it
        finishes leaves with its first token whatever that is, and nothing else
        of the reply depends on the ids. The runner may still reply in full."""
        final = batch.is_final_chunk
        if (
            final is None
            or not any(final)
            or batch.total_seqs_num_decode
            or batch.any_logprobs
            or batch.structured_requests
            or getattr(batch, "multimodal_data", None)
        ):
            return
        for req_id, ends in zip(batch.req_ids, final, strict=True):
            if ends and not _ends_with_one_token(seqs[req_id]):
                return
        self._tag += 1
        self.offered += 1
        batch.first_tokens_tag = self._tag

    def hold(self, reply, streams: list, finished: list) -> tuple[list, list]:
        """Take the prompts ``reply`` finished without their ids out of what
        `Scheduler.postprocess` returned; the rest leaves now. Once a tagged
        reply, also when nothing is left to hold (all aborted)."""
        now = time.monotonic()
        held = _Held(now, -(-reply.first_tokens_rows // self.SIZE_ROWS))
        rest = []
        for seq in finished:
            waits = seq.output_tokens and seq.output_tokens[-1] == TOKEN_LATER
            (held.seqs if waits else rest).append(seq)
        ids = {seq.id for seq in held.seqs}
        ready = []
        for outputs in streams:
            others = []
            for req_id, output in outputs:
                if req_id in ids:
                    held.outputs[req_id] = output
                elif TOKEN_LATER in output.output_tokens:
                    raise RuntimeError(
                        f"request {req_id} goes on after a first token that is "
                        "still on the device"
                    )
                else:
                    others.append((req_id, output))
            if others:
                ready.append(others)
        with self._changed:
            self.passes += 1
            self.prompts += len(held.seqs)
            self._last = held
            tokens = self._early.pop(reply.first_tokens_tag, None)
            if tokens is None:
                self._held[reply.first_tokens_tag] = held
            else:
                self._complete(held, tokens)
        if now - self._last_log >= self.LOG_INTERVAL_S:
            self._log(now)
        return ready, rest

    def schedule_at(self) -> float | None:
        """When to schedule the pass after the one just held (`time.monotonic`);
        None: now."""
        with self._changed:
            held = self._last
            if self._lead_s <= 0 or held is None or not self._held:
                return None
            spans = self._spans[held.size]
            if len(spans) < self.MIN_SPANS:
                return None
            at = held.at + min(spans) - self._lead_s
        return at if at > time.monotonic() else None

    def waited(self, seconds: float) -> None:
        """The engine waited that long for `schedule_at`."""
        self.waits += 1
        self.waits_cut += self.none_out()
        self.wait_s += seconds

    def none_out(self) -> bool:
        """Whether every tagged reply's ids are in."""
        return not self._held

    def wait_none_out(self, timeout_s: float) -> bool:
        """The engine is leaving: let the last ids in first."""
        with self._changed:
            return self._changed.wait_for(self.none_out, timeout_s)

    def _log(self, now: float) -> None:
        with self._changed:
            passes, waits = max(1, self.passes), max(1, self.waits)
            logger.info(
                "%s: [FIRST-TOKENS] last %.0fs: %d passes replied at launch of %d "
                "offered, %d prompts; reply to ids %.1f ms; ids sent to output "
                "queued %.2f ms, at most %.1f; next schedule waited in %d passes, "
                "%.1f ms, %d of them until the ids",
                self._label,
                now - self._last_log,
                self.passes,
                self.offered,
                self.prompts,
                1e3 * self.span_s / passes,
                1e3 * self.emit_s / passes,
                1e3 * self.max_emit_s,
                self.waits,
                1e3 * self.wait_s / waits,
                self.waits_cut,
            )
            self._last_log = now
            self._reset()

    # -- the thread that receives the workers' messages --------------------------

    def arrived(self, tokens: FirstTokens) -> None:
        with self._changed:
            held = self._held.get(tokens.tag)
            if held is None:
                self._early[tokens.tag] = tokens
                return
            self._complete(held, tokens)
            del self._held[tokens.tag]
            self._changed.notify_all()

    def _complete(self, held: _Held, tokens: FirstTokens) -> None:
        streams = []
        for seq in held.seqs:
            output = held.outputs.get(seq.id)
            self._fill(seq, output, int(tokens.tokens[seq.id]))
            if output is not None:
                streams.append((seq.id, output))
        self._emit(streams, held.seqs)
        now = time.monotonic()
        span = max(0.0, now - held.at)
        self._spans[held.size].append(span)
        self.span_s += span
        self.emit_s += now - tokens.sent_at
        self.max_emit_s = max(self.max_emit_s, now - tokens.sent_at)

    def _fill(self, seq, output, token: int) -> None:
        """Every place `Scheduler.postprocess` put `TOKEN_LATER` in, and what it
        settled from it: why the request ended and when its token came."""
        last = seq.num_tokens - 1
        if token < 0 or seq.token_ids[last] != TOKEN_LATER:
            raise RuntimeError(f"request {seq.id}: no first token to fill in")
        seq.token_ids[last] = seq.output_tokens[-1] = seq.last_token = token
        seq.first_token_time = time.time()
        if tracepoints.ON and len(seq.output_tokens) == 1:
            tracepoints.note(tracepoints.D_FIRST, seq.id)
        seq.leave_reason = self._leave_reason(seq, token)
        params = seq.kv_transfer_params_output
        if params is not None:
            # The first of the request, which a preempted one sampled earlier.
            params["first_token_id"] = seq.output_tokens[0]
        if output is not None:
            output.output_tokens = [token]
            output.finish_reason = seq.leave_reason

    def _leave_reason(self, seq, token: int) -> str:
        """`Scheduler.postprocess`'s, of a request that ends with ``token``."""
        end = seq.num_tokens
        for stop in seq.stop_token_sequences:
            if end >= len(stop) and seq.token_ids[end - len(stop) : end] == stop:
                return "stop_sequence"
        if not seq.ignore_eos:
            if token == self._eos_token_id:
                return "eos"
            if token in self._stop_token_ids:
                return f"stop_{token}"
        return "max_tokens"


def _ends_with_one_token(seq) -> bool:
    return (
        seq.max_tokens - seq.num_completion_tokens == 1
        and seq.required_channel is None
        and getattr(seq, "_injected_t0", None) is None
    )


def held_first_tokens(engine, config) -> HeldFirstTokens | None:
    """`HeldFirstTokens` for ``engine``, or None: off, or not the engine it is
    for. Whether the runner's step can (`ModelRunner._first_tokens_follow`) shows
    in its replies."""
    if not envs.ATOM_DSPARK_PD_REPLY_AT_LAUNCH:
        return None
    from atom.kv_transfer.disaggregation import kv_config_has_producer
    from atom.model_engine.scheduler import defers_output

    scheduler = engine.scheduler
    if not kv_config_has_producer(config.kv_transfer_config or {}):
        why = "the engine is not a P/D producer"
    elif not engine.runs_step_hooks or config.pipeline_parallel_size > 1:
        why = "it is for an engine of one stage"
    elif engine.runner_mgr.proc_num != 1:
        why = "it is for one runner a DP rank"
    elif defers_output(config):
        why = "the sampled ids are deferred (ATOM_DSPARK_PD_IMMEDIATE_OUTPUT)"
    elif not getattr(scheduler.kv_connector, "takes_first_token_late", False):
        why = "the KV connector hands the first token on by itself"
    elif engine._release_attention_requests:
        why = "the attention keeps a state of its own for each request"
    elif envs.ATOM_ENABLE_OTEL_TRACE:
        why = "a trace takes a request's end from the scheduler"
    else:
        lead_ms = envs.ATOM_DSPARK_PD_SCHEDULE_LEAD_MS
        logger.info(
            "%s: ATOM_DSPARK_PD_REPLY_AT_LAUNCH: on, the next pass scheduled %s",
            engine.label,
            f"{lead_ms:g} ms ahead" if lead_ms > 0 else "at once",
        )
        output_queue = engine.output_queue

        def emit(streams, finished):
            # As `EngineCore._postprocess` hands them over.
            if streams:
                output_queue.put_nowait(("STREAM", streams))
            if finished:
                output_queue.put_nowait(finished)

        return HeldFirstTokens(
            emit,
            eos_token_id=scheduler.eos_token_id,
            stop_token_ids=scheduler.stop_token_ids,
            lead_s=lead_ms / 1e3,
            label=engine.label,
        )
    logger.warning(
        "%s: ATOM_DSPARK_PD_REPLY_AT_LAUNCH is set but stays off: %s",
        engine.label,
        why,
    )
    return None
