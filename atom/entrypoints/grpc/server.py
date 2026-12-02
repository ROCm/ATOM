# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.grpc.v1.AtomEngine` beside the HTTP server, in the process that owns the
engine: a `grpc.aio` server on its own asyncio loop, in one named daemon thread.
Generate runs on the HTTP routes' own admission and engine calls."""

import asyncio
import contextlib
import json
import logging
import threading
import time
from argparse import Namespace
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from types import ModuleType

import grpc
import setproctitle
from fastapi import HTTPException
from google.protobuf.json_format import MessageToDict

from atom.entrypoints.grpc import atom_grpc_pb2 as pb
from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
from atom.entrypoints.grpc import frames
from atom.entrypoints.grpc.session import OUTBOX, Sessions
from atom.entrypoints.openai.api_compatibility import api_compatibility_for
from atom.entrypoints.openai.frontend_workers import worker_seq_ids
from atom.entrypoints.openai.protocol import (
    CompletionRequest,
    resolve_prompt_token_ids,
    validate_max_tokens,
)
from atom.entrypoints.openai.reasoning import _REASONING_OPEN_MARKERS
from atom.entrypoints.openai.serving_chat import (
    declared_tools,
    normalize_chat_tools,
    validate_chat_tools,
)
from atom.entrypoints.openai.streaming_dispatch import call_soon_unless_closed
from atom.model_engine.request import RequestOutput
from atom.model_engine.sequence import Sequence
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1
from atom.structured_output.validation import (
    raise_for_structured_error,
    schema_from_format,
)

logger = logging.getLogger("atom")

# Also its name in /proc, which threads it starts keep unless they name their own.
THREAD_NAME = "AtomGrpcServer"
# The SamplingParams fields a chat's structured output sets.
STRUCTURED_FIELDS = (
    "required_channel",
    "json_schema",
    "structured_tool_format",
    "structured_reasoning_end",
)
# Sampling's optional fields: CompletionRequest's defaults stand for absent ones.
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "max_tokens", "n")
# n above 1 is served unstreamed and without P/D, where atomesh's placement sends it.
N_STREAMED = "a streamed n above 1 is not served over gRPC; send it unstreamed"
N_TRANSFERRED = "n above 1 with kv_transfer_params (P/D) is not served over gRPC"
# Its prefill answers twice, at dispatch and when done, which Generate does not carry.
EARLY_HANDOFF = "kv_transfer_params.early_handoff (P/D) is not served over gRPC"
ABORTED = "aborted by an Abort for its request_id"
# The engine calls key their state by request_id, which HTTP makes itself.
REQUEST_ID_REQUIRED = "request_id is required"
REQUEST_ID_RUNNING = "request_id {!r} is already running"
STRUCTURED_STOPS = (
    "Structured output does not support ignore_eos or custom stop strings"
)
SESSION_N = "n above 1 is not served over the Session; Generate serves it unstreamed"
# Submissions a Session admits at once; past it, they wait in order for one to end.
SESSION_ADMISSIONS = 64
# Submissions that may wait so; past it, each is rejected OVERLOADED. As many as the
# messages a client may leave unread (OUTBOX): the Session holds neither side unbounded.
SESSION_WAITING = OUTBOX
SESSION_BUSY = "the Session has too many submissions waiting for admission"


class StepOutputs:
    """Engine outputs for the Session, buffered per output thread during a step;
    `flush` hands the step to each Session's loop with one `call_soon_threadsafe`."""

    def __init__(self):
        self._local = threading.local()

    def callback(self, put, end=None) -> Callable[[RequestOutput], None]:
        """A stream callback buffering each output for `put`, called on the running loop;
        `end`, if given, runs there once after the step's last output."""
        loop, local = asyncio.get_running_loop(), self._local

        def buffer(output: RequestOutput) -> None:
            step = getattr(local, "step", None)
            if step is None:
                step = local.step = defaultdict(list)
            step[loop].append((put, end, output))

        return buffer

    def flush(self) -> None:
        step = getattr(self._local, "step", None)
        if not step:
            return
        self._local.step = None
        for loop, outputs in step.items():
            call_soon_unless_closed(loop, _deliver, outputs)


def _deliver(outputs: list[tuple[Callable, Callable | None, RequestOutput]]) -> None:
    ends = {}
    for put, end, output in outputs:
        put(output)
        ends[end] = None
    for end in ends:
        if end is not None:
            end()


class AtomEngineServicer(pb_grpc.AtomEngineServicer):
    """Answers from `api`, the API server module running the engine, as its routes
    do; every RPC not defined here answers UNIMPLEMENTED."""

    def __init__(self, api: ModuleType, model_path: str):
        self.api = api
        self.model_path = model_path  # --model, which the tokenizer loads from
        self.steps = StepOutputs()
        self.sessions = Sessions(api)
        self.live: dict[str, asyncio.Task] = {}  # request_id: its Generate work
        self.aborted: set[asyncio.Task] = set()  # the work an Abort cancelled

    async def Generate(self, request, context):
        """Admitted as `/v1/completions` admits its ids, plus its chat's structured
        output, and run on the route's engine calls; a refusal answered with its
        status. n above 1 is served unstreamed only. An Abort ends it CANCELLED.
        Its request_id must be set and not already running (409)."""
        request_id = request.request_id
        if not request_id or request_id in self.live:
            error = (
                HTTPException(409, REQUEST_ID_RUNNING.format(request_id))
                if request_id
                else ValueError(REQUEST_ID_REQUIRED)
            )
            refusal = pb.GenerateResponse(error=_refusal(error, "Generate"))
            await self._write(context, request, refusal)
            return
        work = self.live[request_id] = asyncio.create_task(
            self._generate(request, context)
        )
        try:
            await work  # cancelling this call, by its client or shutdown, cancels it
        except asyncio.CancelledError:
            if work not in self.aborted:
                raise
            # Its seqs are torn down; gRPC sends no status for a cancelled handler.
            await context.abort(grpc.StatusCode.CANCELLED, ABORTED)
        finally:
            self.aborted.discard(work)
            del self.live[request_id]

    async def _generate(self, request, context) -> None:
        api = self.api
        self._log(request.request_id, "request", request)
        try:
            params, kv_transfer_params, stops = self._admission(request)
            if params.n > 1 and request.stream:
                raise ValueError(N_STREAMED)
            if params.n > 1 and kv_transfer_params is not None:
                raise ValueError(N_TRANSFERRED)
            # An empty repeated field is an absent one.
            prompt = resolve_prompt_token_ids(
                list(request.prompt_token_ids) or None, kv_transfer_params
            )
            if prompt is None:
                raise ValueError("prompt_token_ids is required")
            if request.HasField("structured_output"):
                fields = await self._structured(
                    request, params, kv_transfer_params, stops
                )
                params = replace(params, **fields)
            engine_args = {
                "kv_transfer_params": api._engine_kv_transfer_params(
                    kv_transfer_params
                ),
                "data_parallel_rank": _optional(request, "data_parallel_rank"),
                "dp_session_id": _optional(request, "dp_session_id"),
                "dp_parent_session_id": _optional(request, "dp_parent_session_id"),
                "stop_token_sequences": stops,
                "decode": False,  # token ids out
            }
            if request.stream:
                await self._stream(context, request, prompt, params, engine_args)
                return
            if params.n > 1:
                outputs = await api.generate_async_fanout(
                    prompt, params, request.request_id, **engine_args
                )
            else:
                generation = api.generate_async(
                    prompt, params, request.request_id, **engine_args
                )
                async with contextlib.aclosing(generation):
                    outputs = [output async for output in generation]
            for output in outputs:
                raise_for_structured_error(output["finish_reason"])  # HTTP chat's 500
            for index, output in enumerate(outputs):
                await self._write(context, request, _complete(output, index))
        except Exception as error:  # noqa: BLE001 - answered as `_completions` does
            refusal = pb.GenerateResponse(error=_refusal(error, "Generate"))
            await self._write(context, request, refusal)

    async def _stream(self, context, request, prompt, params, engine_args) -> None:
        """A streamed Generate: HTTP's stream setup and collector, which merges the
        chunks a client leaves unread, then the complete."""
        api, request_id = self.api, request.request_id
        seq_id, collector, prompt_tokens = await api.setup_streaming_request(
            prompt, params, request_id, **engine_args
        )
        finished, completion_tokens, cached = False, 0, 0
        try:
            while not finished:
                chunk = await collector.get()
                ids, finished = chunk["token_ids"], chunk["finished"]
                completion_tokens += len(ids)
                cached = chunk.get("num_cached_tokens") or cached
                if finished:
                    raise_for_structured_error(chunk["finish_reason"])
                if ids:
                    sent = pb.GenerateStreamChunk(
                        token_ids=ids,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached,
                    )
                    await self._write(context, request, pb.GenerateResponse(chunk=sent))
            output = {  # untimed and its ids in the chunks, as an HTTP stream's usage
                "token_ids": (),
                "finish_reason": chunk["finish_reason"],
                "num_tokens_input": prompt_tokens,
                "num_tokens_output": completion_tokens,
                "num_cached_tokens": cached,
                "kv_transfer_output_meta_info": chunk.get("kv_transfer_params"),
            }
            await self._write(context, request, _complete(output))
        finally:
            api.cleanup_stream(seq_id, aborted=not finished)
            api.cleanup_request(request_id)

    async def Abort(self, request, context):
        """Ends the request's Generate call as a cancelled call ends, its seqs
        aborted, then CANCELLED. An unknown or finished request_id is no error."""
        work = self.live.get(request.request_id)
        if work is not None:
            self.aborted.add(work)
            work.cancel()
        return pb.AbortResponse()

    async def PrepareStructuredOutput(self, request, context):
        """The structured-output fields a Generate with the same fields is admitted
        with, each rank's grammar prepared; a refusal answered with its status."""
        try:
            fields = await self._structured(request, *self._admission(request))
        except Exception as error:  # noqa: BLE001 - answered as the chat route does
            error = _refusal(error, "PrepareStructuredOutput")
            return pb.PrepareStructuredOutputResponse(error=error)
        return pb.PrepareStructuredOutputResponse(sampling=_engine_v1(fields))

    def _admission(self, request):
        """The SamplingParams `_completions` admits the request's sampling with, the
        request's kv_transfer_params, and its stop ids as given."""
        api, sampling = self.api, request.sampling
        kv_transfer_params = _kv_transfer_params(request)
        api._validate_kv_transfer_params(kv_transfer_params)
        if kv_transfer_params and kv_transfer_params.get("early_handoff"):
            raise ValueError(EARLY_HANDOFF)
        given = {
            name: getattr(sampling, name)
            for name in SAMPLING_FIELDS
            if sampling.HasField(name)
        }
        completion = CompletionRequest(ignore_eos=sampling.ignore_eos, **given)
        params = api.request_sampling_params(completion)
        stops = [list(stop.ids) for stop in request.stop_token_sequences]
        return params, kv_transfer_params, stops

    async def _structured(self, request, params, kv_transfer_params, stops) -> dict:
        """`STRUCTURED_FIELDS` as `_chat_completions` derives them for the chat the
        request carries, given its SamplingParams, kv_transfer_params and stop ids."""
        api, carried = self.api, request.structured_output
        tools = normalize_chat_tools(_json(carried, "tools_json"))
        message_tools = _json(carried, "message_tools_json", [])
        if not isinstance(message_tools, list):
            raise ValueError("message_tools must be an array")  # noqa: TRY004
        tool_choice = _json(carried, "tool_choice_json")
        response_format = _json(carried, "response_format_json")
        validate_chat_tools(tools, message_tools, tool_choice, response_format)
        kwargs = json.loads(carried.chat_template_kwargs_json or "{}")
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")  # noqa: TRY004
        all_tools = declared_tools(tools, message_tools)
        channel = api.chat_required_channel(tool_choice, all_tools, kwargs)
        chat_params = replace(params, required_channel=channel)
        await api.configure_chat_structured_output(
            chat_params,
            schema_from_format(response_format),
            api.reasoning_channel(
                carried.prompt_opens_reasoning, template_kwargs=kwargs
            ),
            tools=tools,
            all_tools=all_tools,
            tool_choice=tool_choice,
            kv_transfer=kv_transfer_params,
            custom_stops=bool(stops),
        )
        return {name: getattr(chat_params, name) for name in STRUCTURED_FIELDS}

    async def Session(self, request_iterator, context):
        """engine_v1 messages both ways, Ready first, its seq ids in a window of its own;
        once the client's side ends, is cancelled or unreadable, its requests abort."""
        session = self.sessions.open()
        if session is None:
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED, "no Session window free"
            )
        reader = session.reader = asyncio.create_task(
            self._read(session, request_iterator)
        )
        try:
            ready = frames.encode_ready(self.api._get_engine_max_pool_tokens())
            yield pb.Frames(frames=ready)
            while (message := await session.outbox.get()) is not None:
                yield pb.Frames(frames=message)
            if session.failed is not None:
                code = grpc.StatusCode.RESOURCE_EXHAUSTED
                await context.abort(code, session.failed)
            await reader  # how the client's side ended
        except frames.FrameError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        finally:
            # send() cancelled a failed Session's reader; a second cancel could abort a
            # structured admission before its thread enqueues the request.
            if session.failed is None:
                reader.cancel()
            session.close()

    async def _read(self, session, request_iterator) -> None:
        """Admits and aborts what the client sends, until its side ends. Each submission
        is admitted in a task of its own, so an Abort is read while one is pending."""
        admissions: set[asyncio.Task] = set()
        # Past SESSION_ADMISSIONS, each with when it was read.
        waiting: deque[tuple[frames.SubmitRequest, float]] = deque()

        def admit(item: frames.SubmitRequest, received: float) -> None:
            admission = asyncio.create_task(self._admit(session, item, received))
            admissions.add(admission)
            admission.add_done_callback(admitted)

        def admitted(admission: asyncio.Task) -> None:
            admissions.discard(admission)
            if waiting:
                admit(*waiting.popleft())

        try:
            async for message in request_iterator:
                kind, items = frames.decode_client(message.frames)
                received = time.time()  # its requests' arrival, as HTTP's starts
                if kind == "abort":
                    aborted = set(items)
                    unstarted = [w for w in waiting if w[0].seq_id in aborted]
                    if unstarted:  # never admitted: they end now, nothing of them ran
                        kept = [w for w in waiting if w[0].seq_id not in aborted]
                        waiting.clear()
                        waiting.extend(kept)
                        session.end_unstarted(unstarted)
                    session.abort(items)
                    continue
                refused = []
                for item in items:
                    if isinstance(item, frames.Rejection):  # the codec's INVALID
                        refused.append(item)
                    elif (
                        item.seq_id in session.admitting
                        or item.seq_id in session.requests
                    ):
                        in_flight = ValueError(
                            f"seq_id {item.seq_id} is already in flight"
                        )
                        refused.append(_rejected(item.seq_id, in_flight))
                    elif len(admissions) < SESSION_ADMISSIONS:
                        session.admitting[item.seq_id] = item  # an Abort waits for it
                        admit(item, received)
                    elif len(waiting) < SESSION_WAITING:
                        session.admitting[item.seq_id] = item
                        waiting.append((item, received))
                    else:
                        busy = v1.RejectedRequest.OVERLOADED
                        refused.append(
                            frames.Rejection(item.seq_id, SESSION_BUSY, busy)
                        )
                session.reject(refused)
        finally:
            # Its side ended or it was cancelled: what runs aborts now, and its admissions
            # settle as a cancelled submission does, each aborted once it is enqueued.
            session.close()
            try:
                for item, _ in waiting:  # never started: nothing of it to settle
                    session.admitting.pop(item.seq_id, None)
                    session.aborted_while_admitting.discard(item.seq_id)
                waiting.clear()
                for admission in admissions:
                    admission.cancel()
                if admissions:
                    await asyncio.wait(admissions)
            finally:
                session.outbox.put_nowait(None)

    async def _admit(
        self, session, request: frames.SubmitRequest, received: float
    ) -> None:
        """`_submit`, refused alone; an Abort read meanwhile applies once it is added."""
        client_id = request.seq_id
        try:
            await self._submit(session, request, received)
        except Exception as error:  # noqa: BLE001 - refused as Generate is
            # One that ended first had its Completion; its seq_id may be another's now.
            if session.admitting.get(client_id) is request:
                session.reject([_rejected(client_id, error)])
        finally:
            # Unless it ended first and the client has sent its seq_id again.
            aborted = False
            if session.admitting.get(client_id) is request:
                del session.admitting[client_id]
                aborted = client_id in session.aborted_while_admitting
                session.aborted_while_admitting.discard(client_id)
        if aborted:
            session.abort([client_id])

    async def _submit(
        self, session, request: frames.SubmitRequest, received: float
    ) -> None:
        """Admits one RequestSpec as Generate admits a request, under the Session's id
        for it, with the structured fields PrepareStructuredOutput answered. It arrived
        at `received`, when the Session read it."""
        api, given = self.api, request.sampling_params
        seq_id = session.seq_id(request.seq_id)
        # Greedy siblings collapse to one, as Generate's admission collapses them.
        if api._coerce_n(given.n, given.temperature) > 1:
            raise ValueError(SESSION_N)
        if given.logprobs or given.top_logprobs:
            raise ValueError("logprobs are not served over the Session")
        if given.stop_strings and not request.stop_token_sequences:
            raise ValueError("stop strings need their ids in stop_token_sequences")
        # The chat route holds a required call only to the server's own channel.
        channel = given.required_channel
        if channel is not None and channel != api.required_tool_channel:
            raise ValueError("required_channel is not this server's tool-call channel")
        # A grammar takes no custom stop, as Generate and the chat route refuse one.
        grammar = given.json_schema or given.structured_tool_format
        if grammar and (given.ignore_eos or request.stop_token_sequences):
            raise ValueError(STRUCTURED_STOPS)
        kv_transfer_params = request.kv_transfer_params
        api._validate_kv_transfer_params(kv_transfer_params)
        if kv_transfer_params and kv_transfer_params.get("early_handoff"):
            raise ValueError(EARLY_HANDOFF)
        params = api._build_sampling_params(
            temperature=given.temperature,
            max_tokens=validate_max_tokens(given.max_tokens),
            max_tokens_is_default=given.max_tokens_is_default,
            stop_strings=None,  # they arrive as ids, which preprocess takes
            ignore_eos=given.ignore_eos,
            top_k=given.top_k,
            top_p=given.top_p,
        )
        structured = {name: getattr(given, name) for name in STRUCTURED_FIELDS}
        params = replace(params, **structured)
        # An empty prompt buffer is an absent one, as in Generate.
        prompt = resolve_prompt_token_ids(
            request.prompt_token_ids or None, kv_transfer_params
        )
        if prompt is None:
            raise ValueError("prompt_token_ids is required")
        buffer = self.steps.callback(session.put, session.flush)

        def stream_callback(output: RequestOutput) -> None:
            # Timed as the engine delivers it, as Generate times its outputs.
            buffer((output, time.time()))

        preprocessing = asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                api.engine.io_processor.preprocess,
                prompt,
                params,
                stream_callback=stream_callback,
                kv_transfer_params=api._engine_kv_transfer_params(kv_transfer_params),
                data_parallel_rank=request.data_parallel_rank,
                dp_session_id=request.dp_session_id,
                dp_parent_session_id=request.dp_parent_session_id,
                stop_token_sequences=request.stop_token_sequences,
                seq_id=seq_id,
            ),
        )
        session.preparing += 1  # its seq id stays out of reuse until added or dropped
        try:
            seq = await asyncio.shield(preprocessing)
        except asyncio.CancelledError:  # the Session ended: drop the seq once made
            preprocessing.add_done_callback(session.abandon)
            raise
        except BaseException:
            session.abandon(preprocessing)
            raise
        if not session.open:  # closed while it preprocessed: close() aborted none of it
            session.abandon(preprocessing)
            return
        session.preparing -= 1
        session.add(request.seq_id, seq, request.request_id, received)
        try:
            api._validate_sequence_context_length(seq, params)
        except BaseException:
            session.drop(request.seq_id, seq)
            raise
        try:
            await api._submit_engine_requests([seq])
        except asyncio.CancelledError:
            # It reached the engine, which aborts it: the request and its window stay
            # held until flush delivers that end.
            raise
        except BaseException:  # a failed send may have reached one engine (P/D: decode)
            api.cleanup_stream(seq.id, aborted=True)
            session.drop(request.seq_id, seq)
            raise

    async def _write(self, context, request, response) -> None:
        kind = "stream_chunk" if response.HasField("chunk") else "response"
        self._log(request.request_id, kind, response)
        await context.write(response)

    def _log(self, request_id: str, kind: str, message) -> None:
        """`message` in --request-log's file, as the HTTP routes log theirs."""
        if self.api._request_logger is not None:
            data = MessageToDict(message, preserving_proto_field_name=True)
            self.api._log_request_event(kind, request_id, data)

    async def HealthCheck(self, request, context):
        problem = self.api.health_problem()
        return pb.HealthCheckResponse(healthy=problem is None, message=problem or "")

    async def GetModelInfo(self, request, context):
        api, config = self.api, self.api.engine.config
        parser, dialect = api.tool_call_parser_cls, api.reasoning_dialect
        return pb.GetModelInfoResponse(
            model_path=self.model_path,
            tokenizer_path=self.model_path,
            served_model_name=api.model_name,
            max_context_length=config.max_model_len,
            eos_token_ids=config.end_token_ids,
            chat_template=api.tokenizer.chat_template,
            default_chat_template_kwargs_json=json.dumps(
                api.default_chat_template_kwargs
            ),
            reasoning_open_markers=_REASONING_OPEN_MARKERS,
            # None leaves them unset.
            tool_call_format=parser.NAME if parser is not None else None,
            reasoning_end_marker=(
                dialect.think_end_marker if dialect is not None else None
            ),
            usage_on_finish=api_compatibility_for(
                api.custom_message_encoder
            ).usage_on_finish,
            implicit_reasoning_opener=(
                api.reasoning_dialect.prompt_open_marker
                if api.model_starts_in_reasoning and api.reasoning_dialect
                else None
            ),
            reasoning_toggle_json=(
                json.dumps(list(api.reasoning_toggle)) if api.reasoning_toggle else ""
            ),
        )

    async def GetServerInfo(self, request, context):
        kv_transfer_info = self.api.kv_transfer_info_body()
        kv_transfer_info.pop("early_handoff", None)  # `EARLY_HANDOFF`
        return pb.GetServerInfoResponse(
            protocol_version=pb.PROTOCOL_VERSION_CURRENT,
            kv_transfer_info_json=json.dumps(kv_transfer_info),
            server_info_json=json.dumps(self.api.server_info_body()),
            kv_event_sources_json=json.dumps(self.api.engine.core_mgr.kv_event_sources),
        )


def _optional(message, name: str, default=None):
    return getattr(message, name) if message.HasField(name) else default


def _json(message, name: str, default=None):
    """`message`'s optional JSON field `name`, parsed; `default` when it is absent."""
    return json.loads(getattr(message, name)) if message.HasField(name) else default


def _kv_transfer_params(request) -> dict | None:
    """The request's kv_transfer_params, a JSON object as the HTTP routes take it."""
    if not request.HasField("kv_transfer_params_json"):
        return None
    params = json.loads(request.kv_transfer_params_json)
    if params is not None and not isinstance(params, dict):
        raise ValueError("kv_transfer_params must be a JSON object")
    return params


def _complete(output: dict, index: int = 0) -> pb.GenerateResponse:
    """One seq's answer, in generate_async's shape, as Generate's complete."""
    complete = pb.GenerateComplete(
        output_ids=output["token_ids"],
        finish_reason=output["finish_reason"],
        prompt_tokens=output["num_tokens_input"],
        completion_tokens=output["num_tokens_output"],
        cached_tokens=output.get("num_cached_tokens", 0),
        ttft_s=output.get("ttft", 0.0),
        tpot_s=output.get("tpot", 0.0),
        latency_s=output.get("latency", 0.0),
        index=index,
    )
    kv_transfer_params = output.get("kv_transfer_output_meta_info")
    if kv_transfer_params is not None:
        complete.kv_transfer_params_json = json.dumps(kv_transfer_params)
    return pb.GenerateResponse(complete=complete)


def _engine_v1(fields: dict) -> v1.SamplingParams:
    """`STRUCTURED_FIELDS` in an engine_v1 SamplingParams, its other fields unset."""
    sampling = v1.SamplingParams(
        structured_reasoning_end=fields["structured_reasoning_end"]
    )
    for name in ("json_schema", "structured_tool_format"):
        if fields[name] is not None:
            setattr(sampling, name, fields[name])
    if fields["required_channel"] is not None:
        channel = v1.RequiredChannel(**vars(fields["required_channel"]))
        sampling.required_channel.CopyFrom(channel)
    return sampling


def _refusal(error: Exception, rpc: str) -> pb.GenerateError:
    """`error` as the HTTP routes answer it: an HTTPException keeps its status, a
    ValueError is a 400 and anything else a 500."""
    if isinstance(error, HTTPException):
        status, message = error.status_code, str(error.detail)
    elif isinstance(error, ValueError):
        logger.error("Validation error in %s: %s", rpc, error)
        status, message = 400, str(error)
    else:
        logger.error("Error in %s", rpc, exc_info=error)
        status, message = 500, str(error)
    return pb.GenerateError(message=message, http_status=status)


def _rejected(seq_id: int, error: Exception) -> frames.Rejection:
    """`error` as Generate answers it, with the code atomesh reads back as that status:
    INVALID for a 4xx, OVERLOADED for 503 and INTERNAL otherwise."""
    refusal, codes = _refusal(error, "Session"), v1.RejectedRequest
    if 400 <= refusal.http_status < 500:
        code = codes.INVALID
    elif refusal.http_status == 503:
        code = codes.OVERLOADED
    else:
        code = codes.INTERNAL
    return frames.Rejection(seq_id, refusal.message, code)


def startup_refusal(tokenizer) -> str | None:
    """Why --grpc-port cannot serve with `tokenizer`, or None: GetModelInfo carries
    one chat template, and atomesh's tokenizer reads only one."""
    template = tokenizer.chat_template
    if isinstance(template, dict):
        names = ", ".join(map(str, template))
        return (
            f"--grpc-port serves one chat template, and this tokenizer has named "
            f"ones ({names}); pick one with --chat-template"
        )
    return None


def start_grpc_server(api: ModuleType, args: Namespace) -> Callable[[], None]:
    """Serve AtomEngine on `--host`:`--grpc-port`; once it listens, return its stop,
    or raise why it cannot listen."""
    # The API process's own ids wrap inside [0, 2^24), window -1 in worker_seq_ids'
    # numbering: below every Session's window.
    Sequence.counter = worker_seq_ids(-1, next(Sequence.counter))
    host = f"[{args.host}]" if ":" in args.host else args.host  # an IPv6 address
    address, servicer = f"{host}:{args.grpc_port}", AtomEngineServicer(api, args.model)
    # Before the listener starts: the per-step flush hands each Session its step.
    core_mgr = api.engine.core_mgr
    core_mgr._flush_stream_batch_fn = api.chain_flush(
        core_mgr._flush_stream_batch_fn, servicer.steps.flush
    )
    listening = Future()
    thread = threading.Thread(
        target=_run, args=(address, servicer, listening), name=THREAD_NAME, daemon=True
    )
    thread.start()
    loop, stopping = listening.result()

    def stop() -> None:
        """Refuses new calls and ends the running ones, their seqs aborted; run before
        the engine closes, which would leave them waiting forever."""
        loop.call_soon_threadsafe(stopping.set)
        thread.join()  # server.stop returns before the calls' teardown has run

    return stop


def _run(address: str, servicer: AtomEngineServicer, listening: Future) -> None:
    setproctitle.setthreadtitle(THREAD_NAME)
    asyncio.run(_serve(address, servicer, listening))


async def _serve(address: str, servicer: AtomEngineServicer, listening: Future) -> None:
    # Without SO_REUSEPORT a second server on the port fails, not shares it; a long
    # prompt's Generate or a Session's SubmitBatch may pass gRPC's default 4 MiB.
    options = [("grpc.so_reuseport", 0), ("grpc.max_receive_message_length", -1)]
    try:
        server = grpc.aio.server(options=options)
        pb_grpc.add_AtomEngineServicer_to_server(servicer, server)
        server.add_insecure_port(address)  # raises when the port is taken
        await server.start()
    except Exception as error:  # noqa: BLE001 - start_grpc_server raises it
        listening.set_exception(error)
        return
    stopping = asyncio.Event()
    listening.set_result((asyncio.get_running_loop(), stopping))
    await stopping.wait()
    # Stopped here, not from another task: asyncio.run would cancel that one.
    await server.stop(None)
