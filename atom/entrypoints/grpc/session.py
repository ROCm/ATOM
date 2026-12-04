# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Session RPC's state: each Session's engine ids in a window of their own, one
Submission per request, and per engine step one StreamBatch per Session, then an
id-free item per request it ended."""

import asyncio
import enum
import logging
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import partial

from atom.entrypoints.grpc import frames
from atom.entrypoints.openai.frontend_workers import worker_seq_id_base, worker_seq_ids
from atom.entrypoints.openai.protocol import resolve_prompt_token_ids
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1
from atom.utils import envs

logger = logging.getLogger("atom")

SEQ_IDS = worker_seq_id_base(0)  # a window's size: a client's seq ids lie below it
WINDOWS = 127  # window k's engine ids are worker_seq_ids(k)'s; 127 stay inside int32
# Messages a client may leave unread; one more fails its Session, which bounds the
# memory a client that stops reading holds in the API process.
OUTBOX = 4096
# Submissions a Session admits at once; past it, they wait in order for one to end.
ADMISSIONS = 64
# Submissions that may wait so; past it, each is rejected OVERLOADED. As many as the
# messages a client may leave unread: the Session holds neither side unbounded.
WAIT_LIMIT = OUTBOX
BUSY = "the Session has too many submissions waiting for admission"
ABORTED = "aborted"  # the engine's finish reason for an aborted request
STRUCTURED_ERROR = "structured_output_error"  # a grammar failure's finish reason
STRUCTURED_FAILED = "Structured decoding failed for this request"  # HTTP chat's 500
# An early-handoff prefill that ended without handing its KV off, after its handoff
# was answered: Generate's 502, a Rejected item on the Session.
EARLY_PREFILL_FAILED = "P/D early handoff: the prefill ended without a handoff ({})"


class State(enum.Enum):
    WAITING = enum.auto()  # read past ADMISSIONS; its admission has not begun
    PREPARING = enum.auto()  # in admission, until the engine has it
    RUNNING = enum.auto()  # the engine has it; it ends through flush
    ENDED = enum.auto()


@dataclass(eq=False)
class Submission:
    """One request of a Session, under the engine id it was given when read."""

    request: frames.SubmitRequest
    received: float  # when the Session read it, its arrival as HTTP's starts
    engine_id: int
    state: State = State.WAITING
    aborted: bool = False  # an Abort read while it prepared, applied once it runs
    preprocessing: asyncio.Future | None = None  # its preprocess, once begun
    seq: object = None  # its Sequence, once preprocessed
    first_token_time: float = 0.0
    cached_tokens: int = 0  # the engine's count, from its latest output
    early_prefill: bool = False  # a prefill whose handoff is answered before it ends

    @property
    def client_id(self) -> int:
        return self.request.seq_id


class Sessions:
    """The windows of the open Sessions; a freed one goes to the back of the line."""

    def __init__(self, api, admit):
        self.api = api
        self.admit = admit  # admit(session, submission): its admission, a coroutine
        self.free = deque(range(WINDOWS))
        # Kept across a window's Sessions: an engine id returns only after 2^24 newer
        # requests, by when CoreManager has long forgotten it, as for HTTP's ids.
        self.engine_ids = [worker_seq_ids(window) for window in range(WINDOWS)]

    def open(self) -> "Session | None":
        """A Session in the next free window; None while every window is held."""
        return Session(self, self.free.popleft()) if self.free else None


class Session:
    """One Session call: its Submissions and its messages to the client. Its window
    returns once the call has ended and its last Submission has too."""

    def __init__(self, sessions: Sessions, window: int):
        self.sessions, self.api = sessions, sessions.api
        self.window, self.engine_ids = window, sessions.engine_ids[window]
        self.live: dict[int, Submission] = {}  # by client seq_id, until each ends
        self.by_engine: dict[int, Submission] = (
            {}
        )  # each not ended; they hold the window
        self.waiting: deque[Submission] = deque()  # the WAITING ones, in order
        self.admissions: set[asyncio.Task] = set()
        # The step being delivered: each output with when the engine delivered it.
        self.pending: list[tuple[RequestOutput, float]] = []
        self.put = self.pending.append  # where each output goes as a step is delivered
        self.outbox: asyncio.Queue = asyncio.Queue()  # message frames; None ends them
        self.open = True
        self.failed: str | None = None  # why the Session failed its client's call
        self.reader: asyncio.Task | None = None  # admits the client's messages
        self.packs_ints = False  # its client reads packed int lists

    def submit(self, item, received: float) -> frames.Rejection | None:
        """Admits `item`, or queues it past ADMISSIONS; the Rejection of one the codec
        refused, one not below SEQ_IDS, one already in flight, or one past WAIT_LIMIT.
        """
        if isinstance(item, frames.Rejection):
            return item
        client_id = item.seq_id
        if client_id >= SEQ_IDS:
            reason = f"seq_id {client_id} is not below {SEQ_IDS}"
            return frames.Rejection(client_id, reason, frames.INVALID)
        if client_id in self.live:
            reason = f"seq_id {client_id} is already in flight"
            return frames.Rejection(client_id, reason, frames.INVALID)
        full = len(self.admissions) >= ADMISSIONS
        if full and len(self.waiting) >= WAIT_LIMIT:
            return frames.Rejection(client_id, BUSY, v1.RejectedRequest.OVERLOADED)
        submission = self.enter(item, received)
        if full:
            self.waiting.append(submission)
        else:
            self._admit(submission)
        return None

    def enter(self, request: frames.SubmitRequest, received: float) -> Submission:
        """`request` as a WAITING Submission of this Session, under a new engine id."""
        submission = Submission(request, received, next(self.engine_ids))
        self.live[submission.client_id] = submission
        self.by_engine[submission.engine_id] = submission
        return submission

    def _admit(self, submission: Submission) -> None:
        submission.state = State.PREPARING
        admission = asyncio.create_task(self.sessions.admit(self, submission))
        self.admissions.add(admission)
        admission.add_done_callback(partial(self._admitted, submission))

    def _admitted(self, submission: Submission, admission: asyncio.Task) -> None:
        self.admissions.discard(admission)
        # Cancelled before it began: nothing of it ran. One cancelled in preprocess
        # ends once its seq is made.
        if submission.state is State.PREPARING and submission.preprocessing is None:
            self._end(submission)
        if self.waiting:
            self._admit(self.waiting.popleft())

    def started(self, submission: Submission, aborting: bool = False) -> None:
        """The engine has `submission`, and is `aborting` it or not: unless it is, an
        Abort read while it prepared, or the end of the call, applies now. One that
        already ended through flush stays ended."""
        if submission.state is not State.PREPARING:
            return
        submission.state = State.RUNNING
        if not aborting and (submission.aborted or not self.open):
            self.api.cleanup_stream(submission.engine_id, aborted=True)

    def refuse(self, submission: Submission, rejection: frames.Rejection) -> None:
        """Ends `submission`, which the engine does not have, answered by `rejection`;
        one that already ended had its Completions item."""
        if submission.state is State.ENDED:
            return
        self.forget(submission)
        if self.open:
            self.send(frames.encode_rejected([rejection]))

    def forget(self, submission: Submission) -> None:
        """Ends `submission`, which the engine does not have: its seq, if made, goes."""
        if submission.seq is not None:
            self.api.engine.io_processor.requests.pop(submission.engine_id, None)
        self._end(submission)

    def abandon(self, submission: Submission, preprocessing: asyncio.Future) -> None:
        """Ends `submission`, whose call ended while it preprocessed: the seq its
        preprocess made, if any, goes."""
        if not preprocessing.cancelled() and preprocessing.exception() is None:
            self.api.engine.io_processor.requests.pop(preprocessing.result().id, None)
        self._end(submission)

    def reject(self, refused: list[frames.Rejection]) -> None:
        if refused and self.open:
            self.send(frames.encode_rejected(refused))

    def abort(self, client_ids) -> None:
        """Aborts each as a dropped HTTP stream is aborted: a waiting one ends now with
        its Completions item, one in admission once the engine has it, and a running
        one through the engine, which ends it with its Completions item."""
        unstarted, now = [], time.time()
        for client_id in client_ids:
            submission = self.live.get(client_id)
            if submission is None:
                continue
            if submission.state is State.WAITING:
                unstarted.append(_unstarted(submission, now))
                self._end(submission)
            elif submission.state is State.PREPARING:
                submission.aborted = True
            else:
                self.api.cleanup_stream(submission.engine_id, aborted=True)
        if unstarted:  # their prompts go now, not when a slot frees
            waiting = (s for s in self.waiting if s.state is State.WAITING)
            self.waiting = deque(waiting)
            if self.open:
                self.send(frames.encode_completions(unstarted))

    def close(self) -> None:
        """The call has ended: every Submission not ended is aborted."""
        if self.open:
            self.open = False
            self.abort(list(self.live))
        self._release()

    async def settle(self) -> None:
        """Cancels the admissions under way and waits for them; each settles as a
        cancelled submission does."""
        for admission in self.admissions:
            admission.cancel()
        if self.admissions:
            await asyncio.wait(self.admissions)

    def send(self, message: list[bytes]) -> None:
        """Queues `message` for the client; past OUTBOX unread ones, the Session fails
        instead: its messages dropped, its requests aborted, its call ended."""
        if not self.open:
            return
        if self.outbox.qsize() < OUTBOX:
            self.outbox.put_nowait(message)
            return
        self.failed = f"the client left {OUTBOX} Session messages unread"
        logger.error("Session window %s: %s", self.window, self.failed)
        while not self.outbox.empty():
            self.outbox.get_nowait()
        self.close()
        if self.reader is not None:  # admits nothing after close() aborted what it held
            self.reader.cancel()
        self.outbox.put_nowait(None)

    def flush(self) -> None:
        """The step's outputs: one StreamBatch of those carrying ids or an early
        handoff, then a Completions item, or a Rejected one, for each request the
        step ended."""
        pending = self.pending[:]
        self.pending.clear()  # the list `put` appends to
        entries, done = [], []
        for output, delivered in pending:
            submission = self.by_engine.get(output.request_id)
            if submission is None or submission.seq is None:  # ended without running
                continue
            submission.cached_tokens = (
                output.num_cached_tokens or submission.cached_tokens
            )
            if output.output_tokens:
                if not submission.first_token_time:
                    submission.first_token_time = delivered
                streamed = output
                if output.kv_transfer_params_output is not None:
                    streamed = _streamed(output)
                entries.append((submission.client_id, streamed))
            elif not output.finished and output.kv_transfer_params_output is not None:
                # An early-handoff prefill's handoff: the one entry that carries its
                # kv_transfer_params before the request ends.
                entries.append((submission.client_id, output))
            if output.finished:
                done.append((submission, _completion(submission, output, delivered)))
        if self.open and entries:
            self.send(frames.encode_stream(entries))
        failed = [c for _, c in done if c.leave_reason == STRUCTURED_ERROR]
        # Its decode was sent at the handoff and waits for a KV that will not come:
        # the router must read its end as a failure, as it reads Generate's 502.
        unhanded = [
            c
            for submission, c in done
            if submission.early_prefill
            and not self.api._prefill_succeeded(c.leave_reason)
        ]
        refused = failed + unhanded
        completed = [c for _, c in done if all(c is not r for r in refused)]
        if self.open and refused:  # HTTP chat answers a grammar failure with a 500
            code = v1.RejectedRequest.INTERNAL
            rejections = [
                frames.Rejection(c.seq_id, STRUCTURED_FAILED, code) for c in failed
            ] + [
                frames.Rejection(
                    c.seq_id, EARLY_PREFILL_FAILED.format(c.leave_reason), code
                )
                for c in unhanded
                if c.leave_reason != STRUCTURED_ERROR
            ]
            self.send(frames.encode_rejected(rejections))
        if self.open and completed:
            try:
                self.send(frames.encode_completions(completed, self.packs_ints))
            except TypeError:  # kv_transfer_params engine_v1 cannot carry
                for completion in completed:
                    self.send(_completed_or_rejected(completion, self.packs_ints))
        for submission, _ in done:
            self._end(submission)  # its seq_id is the client's again
            self.api.cleanup_stream(submission.engine_id)

    def _end(self, submission: Submission) -> None:
        if submission.state is State.ENDED:
            return
        submission.state = State.ENDED
        del self.live[submission.client_id]
        del self.by_engine[submission.engine_id]
        self._release()

    def _release(self) -> None:
        if not self.open and not self.by_engine and self.window is not None:
            self.sessions.free.append(self.window)
            self.window = None


def _streamed(output: RequestOutput) -> RequestOutput:
    """`output` for a StreamBatch: its kv_transfer_params go in its Completions item."""
    return replace(output, kv_transfer_params_output=None)


def _returned_kv(submission: Submission, output: RequestOutput) -> dict | None:
    """The kv_transfer_params_output its Completions item carries: a prefill request's,
    which its router hands to the decode instance. A decode request's is this
    instance's own block table (an id per prompt block), which no router reads; it
    stays here unless ATOM_GRPC_DECODE_KV_OUTPUT asks for it."""
    returned = output.kv_transfer_params_output
    if returned is None or envs.ATOM_GRPC_DECODE_KV_OUTPUT:
        return returned
    sent = submission.request.kv_transfer_params or {}
    return None if sent.get("do_remote_prefill") else returned


def _completion(
    submission: Submission, output: RequestOutput, delivered: float
) -> frames.Completion:
    """Its Completions item: no ids, which its StreamBatch entries carried."""
    return frames.Completion(
        seq_id=submission.client_id,
        completion_token_ids=[],
        leave_reason=output.finish_reason or "",
        num_prompt_tokens=submission.seq.num_prompt_tokens,
        num_cached_tokens=submission.cached_tokens,
        arrive_time=submission.received,
        first_token_time=submission.first_token_time,
        leave_time=delivered,
        kv_transfer_params_output=_returned_kv(submission, output),
        external_request_id=submission.request.request_id,
    )


def _unstarted(submission: Submission, now: float) -> frames.Completion:
    """The Completions item of one aborted before its admission began, as an
    engine-aborted request ends."""
    return frames.Completion(
        seq_id=submission.client_id,
        completion_token_ids=[],
        leave_reason=ABORTED,
        num_prompt_tokens=_prompt_length(submission.request),
        arrive_time=submission.received,
        leave_time=now,
        external_request_id=submission.request.request_id,
    )


def _completed_or_rejected(completion: frames.Completion, packed: bool) -> list[bytes]:
    """Its Completions item, or a Rejected INTERNAL one as Generate answers a 500."""
    try:
        return frames.encode_completions([completion], packed)
    except TypeError as error:
        logger.error("Session seq_id %d: %s", completion.seq_id, error)
        code = v1.RejectedRequest.INTERNAL
        refused = frames.Rejection(completion.seq_id, str(error), code)
        return frames.encode_rejected([refused])


def _prompt_length(request: frames.SubmitRequest) -> int:
    """Its prompt's length as its admission reads it; 0 for one admission refuses."""
    try:
        prompt = resolve_prompt_token_ids(
            request.prompt_token_ids or None, request.kv_transfer_params
        )
    except ValueError:
        return 0
    return len(prompt or ())
