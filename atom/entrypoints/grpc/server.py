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
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from types import ModuleType

import grpc
import setproctitle
import xxhash
from fastapi import HTTPException
from google.protobuf.json_format import MessageToDict

from atom.entrypoints.grpc import atom_grpc_pb2 as pb
from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
from atom.entrypoints.grpc import frames
from atom.entrypoints.grpc.session import EARLY_PREFILL_FAILED, Sessions
from atom.entrypoints.openai.api_compatibility import api_compatibility_for
from atom.entrypoints.openai.frontend_workers import worker_seq_ids
from atom.entrypoints.openai.protocol import (
    CompletionRequest,
    ServerAborted,
    resolve_prompt_token_ids,
)
from atom.entrypoints.openai.reasoning import _REASONING_OPEN_MARKERS
from atom.entrypoints.openai.serving_chat import (
    declared_tools,
    normalize_chat_tools,
    validate_chat_tools,
)
from atom.entrypoints.openai.streaming_dispatch import call_soon_unless_closed
from atom.model_engine.request import RequestOutput
from atom.model_engine.segment_tokenizer import PrefixEncoding
from atom.model_engine.sequence import Sequence
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1
from atom.structured_output.validation import (
    raise_for_structured_error,
    schema_from_format,
)
from atom.utils import envs

logger = logging.getLogger("atom")

# Also its name in /proc, which threads it starts keep unless they name their own.
THREAD_NAME = "AtomGrpcServer"
# The shortest interval at which a client may ping a connection carrying no data.
MIN_PING_INTERVAL_MS = 10_000
# The SamplingParams fields a chat's structured output sets.
STRUCTURED_FIELDS = frames.STRUCTURED_FIELDS
# Sampling's optional fields: CompletionRequest's defaults stand for absent ones.
SAMPLING_FIELDS = frames.SAMPLING_FIELDS
# n above 1 is served unstreamed and without P/D, where atomesh's placement sends it.
N_STREAMED = "a streamed n above 1 is not served over gRPC; send it unstreamed"
N_TRANSFERRED = "n above 1 with kv_transfer_params (P/D) is not served over gRPC"
EARLY_RANK_UNKNOWN = "P/D early handoff: DP rank unknown at dispatch"
ABORTED = "aborted by an Abort for its request_id"
# The engine calls key their state by request_id, which HTTP makes itself.
REQUEST_ID_REQUIRED = "request_id is required"
REQUEST_ID_RUNNING = "request_id {!r} is already running"
STRUCTURED_STOPS = (
    "Structured output does not support ignore_eos or custom stop strings"
)
SESSION_N = "n above 1 is not served over the Session; Generate serves it unstreamed"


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
        self.sessions = Sessions(api, self._admit)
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
            params, kv_transfer_params, stops = self._generate_admission(request)
            if params.n > 1 and request.stream:
                raise ValueError(N_STREAMED)
            if params.n > 1 and kv_transfer_params is not None:
                raise ValueError(N_TRANSFERRED)
            if request.stream and kv_transfer_params:
                # A streamed prefill answers once, when it ends: the relay.
                kv_transfer_params = {
                    k: v for k, v in kv_transfer_params.items() if k != "early_handoff"
                }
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
                if outputs[0].get("_early_prefill") is not None:
                    await self._early_prefill(context, request, outputs[0])
                    return
            for output in outputs:
                raise_for_structured_error(output["finish_reason"])  # HTTP chat's 500
            for index, output in enumerate(outputs):
                await self._write(context, request, _complete(output, index))
        except Exception as error:  # noqa: BLE001 - answered as `_completions` does
            refusal = pb.GenerateResponse(error=_refusal(error, "Generate"))
            await self._write(context, request, refusal)

    async def _early_prefill(self, context, request, output: dict) -> None:
        """An early-handoff prefill's two answers: its handoff now, as a chunk, and its
        complete when the prefill ends. A call that ends first aborts the prefill."""
        early = output["_early_prefill"]
        try:
            handoff = pb.GenerateStreamChunk(
                prompt_tokens=output["num_tokens_input"],
                kv_transfer_params_json=json.dumps(
                    output["kv_transfer_output_meta_info"]
                ),
            )
            await self._write(context, request, pb.GenerateResponse(chunk=handoff))
            done = await asyncio.shield(early.task)
        except BaseException:
            early.abort()  # the router left, or its decode failed: nobody reads it
            raise
        if not done["ok"]:
            reason = EARLY_PREFILL_FAILED.format(done["finish_reason"])
            raise HTTPException(status_code=502, detail=reason)
        ended = {**output, "finish_reason": done["finish_reason"]}
        ended["kv_transfer_output_meta_info"] = None  # the chunk carried it
        await self._write(context, request, _complete(ended))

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
        except ServerAborted:
            finished = True  # the engine ended it: nothing to abort there
            raise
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
            admitted = self._generate_admission(request)
            fields = await self._structured(request, *admitted)
        except Exception as error:  # noqa: BLE001 - answered as the chat route does
            error = _refusal(error, "PrepareStructuredOutput")
            return pb.PrepareStructuredOutputResponse(error=error)
        return pb.PrepareStructuredOutputResponse(sampling=_engine_v1(fields))

    def _admission(self, sampling: dict, ignore_eos: bool, kv_transfer_params):
        """The SamplingParams `_completions` admits these sampling fields with, absent
        ones its defaults, once the request's kv_transfer_params pass its checks.
        Generate and the Session both admit their requests' sampling here."""
        api = self.api
        api._validate_kv_transfer_params(kv_transfer_params)
        completion = CompletionRequest(ignore_eos=ignore_eos, **sampling)
        return api.request_sampling_params(completion)

    def _generate_admission(self, request):
        """A Generate request's SamplingParams, kv_transfer_params and stop ids."""
        sampling = request.sampling
        given = {
            name: getattr(sampling, name)
            for name in SAMPLING_FIELDS
            if sampling.HasField(name)
        }
        kv_transfer_params = _kv_transfer_params(request)
        params = self._admission(given, sampling.ignore_eos, kv_transfer_params)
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
        session.packs_ints = _reads_packed_ints(context)
        if _reads_prefill_pull(context):
            self.sessions.join(session)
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
            counts = ", ".join(f"{k} {n}" for k, n in self.sessions.counts.items())
            logger.info("[grpc] Session ended; all Sessions so far: %s", counts)

    async def _read(self, session, request_iterator) -> None:
        """Submits and aborts what the client sends, until its side ends. Each submission
        is admitted in a task of its own, so an Abort is read while one is pending."""
        try:
            async for message in request_iterator:
                kind, items = frames.decode_client(message.frames)
                received = time.time()  # its requests' arrival, as HTTP's starts
                if kind == "abort":
                    session.abort(items)
                    continue
                session.read_count += len(items)
                submitted = (session.submit(item, received) for item in items)
                session.reject([refused for refused in submitted if refused])
        finally:
            # Its side ended or it was cancelled: what runs aborts now, and its admissions
            # settle as a cancelled submission does, each aborted once it is enqueued.
            session.close()
            try:
                await session.settle()
            finally:
                session.outbox.put_nowait(None)

    async def _admit(self, session, submission) -> None:
        """`_submit`, refused alone."""
        try:
            await self._submit(session, submission)
        except Exception as error:  # noqa: BLE001 - refused as Generate is
            session.refuse(submission, _rejected(submission.client_id, error))

    async def _submit(self, session, submission) -> None:
        """Admits one RequestSpec as Generate admits a request, under its engine id, with
        the structured fields PrepareStructuredOutput answered; the engine has it once
        this returns, or once it is cancelled after the seq was sent."""
        api, request = self.api, submission.request
        kv_transfer_params = request.kv_transfer_params
        params = self._admission(
            request.sampling, request.ignore_eos, kv_transfer_params
        )
        # The Session's own limit: one sequence per request (greedy siblings collapse).
        if params.n > 1:
            raise ValueError(SESSION_N)
        # The structured fields arrive prepared: held to what the chat route allows.
        structured = request.structured
        channel = structured["required_channel"]
        if channel is not None and channel != api.required_tool_channel:
            raise ValueError("required_channel is not this server's tool-call channel")
        grammar = structured["json_schema"] or structured["structured_tool_format"]
        if grammar and (params.ignore_eos or request.stop_token_sequences):
            raise ValueError(STRUCTURED_STOPS)
        params = replace(params, **structured)
        # An empty prompt buffer is an absent one, as in Generate.
        prompt = resolve_prompt_token_ids(
            request.prompt_token_ids or None, kv_transfer_params
        )
        if prompt is None:
            raise ValueError("prompt_token_ids is required")
        # The chain the router hashed is of the ids it sent, and of no others; and
        # it is read only where this server's clients are trusted to hash.
        chain = request.prompt_hash_chain
        if (
            prompt is not request.prompt_token_ids
            or not envs.ATOM_GRPC_ROUTER_PREFIX_HASH
        ):
            chain = None
        buffer = self.steps.callback(session.put, session.flush)
        # A prefill asked for an early handoff runs as HTTP runs it: as a chunked
        # transfer whose handoff this answers before the prefill ends.
        early_params = api._early_handoff_params(kv_transfer_params)
        if early_params is not None:
            kv_transfer_params = early_params
            # flush rejects one that hands nothing off
            submission.early_transfer = early_params["transfer_id"]

        def stream_callback(output: RequestOutput) -> None:
            # Timed as the engine delivers it, as Generate times its outputs.
            buffer((output, time.time()))

        preprocessing = asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                _preprocess,
                api.engine.io_processor,
                chain,
                prompt,
                params,
                stream_callback=stream_callback,
                kv_transfer_params=api._engine_kv_transfer_params(kv_transfer_params),
                data_parallel_rank=request.data_parallel_rank,
                dp_session_id=request.dp_session_id,
                dp_parent_session_id=request.dp_parent_session_id,
                stop_token_sequences=request.stop_token_sequences,
                seq_id=submission.engine_id,
            ),
        )
        submission.preprocessing = preprocessing
        try:
            seq = await asyncio.shield(preprocessing)
        except asyncio.CancelledError:  # the call ended: its seq goes once made
            preprocessing.add_done_callback(partial(session.abandon, submission))
            raise
        if not session.open:  # closed while it preprocessed: close() aborted none of it
            session.abandon(submission, preprocessing)
            return
        submission.seq = seq
        session.preprocessed(submission, seq, chain)
        # The id its router follows it by in the routing events (kv_events).
        seq.routed_request_id = request.request_id
        api._validate_sequence_context_length(seq, params)
        if early_params is not None:
            # The handoff is answered when P's scheduler schedules the prefill, as
            # HTTP holds its line 1 (`_wait_until_scheduled`): a request still queued
            # on P reserves nothing on D. Expected before the submit: P may schedule
            # the request at once. The notice comes on the listener's thread.
            loop = asyncio.get_running_loop()
            api._early_answers().expect(
                submission.early_transfer,
                partial(call_soon_unless_closed, loop, session.scheduled, submission),
            )
        try:
            await api._submit_engine_requests([seq])
        except asyncio.CancelledError:
            # It reached the engine, which aborts it and ends it through flush.
            session.started(submission, aborting=True)
            raise
        except BaseException:  # a failed send may have reached one engine (P/D: decode)
            api.cleanup_stream(seq.id, aborted=True)
            raise
        session.started(submission)
        if early_params is None:
            return
        if seq.pd_routed_dp_rank is None:
            # Admitted where the rank is not reported: no decode could find this
            # source. Ended like an aborted request, as HTTP fails it closed.
            # Its Rejected item says why, as HTTP's error does.
            submission.early_failure = EARLY_RANK_UNKNOWN
            api.cleanup_stream(seq.id, aborted=True)
            logger.error("Session seq %d: %s", seq.id, EARLY_RANK_UNKNOWN)
            return
        # Scheduled while the submit was on its way: answered now that the rank is known.
        session.hand_off(submission)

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
        server_info = {
            **self.api.server_info_body(),
            # What a Session's client hashes its prompt chains by; 0: it sends none.
            "prefix_hash_block_size": _router_hash_block_size(self.api.engine),
            # Whether a Session's client may send Value.int_list_value.
            "packed_int_lists": envs.ATOM_GRPC_PACKED_INT_LISTS,
            # What the Sessions did with both so far (`session.COUNTS`).
            "session_counts": dict(self.sessions.counts),
            # Whether a Session sends PrefillPull to a client that reads it.
            "prefill_pull": envs.ATOM_PREFILL_PULL,
        }
        if envs.ATOM_PREFILL_PULL:
            # What each rank can take now, before it is shared between the Sessions.
            names = ("rank", "want_tokens", "want_requests", "backlog_tokens")
            server_info["prefill_pull_ranks"] = [
                dict(zip(names, figures)) for figures in self.sessions.figures()
            ]
            server_info["prefill_pull_sessions"] = len(self.sessions.pulling)
        return pb.GetServerInfoResponse(
            protocol_version=pb.PROTOCOL_VERSION_CURRENT,
            kv_transfer_info_json=json.dumps(kv_transfer_info),
            server_info_json=json.dumps(server_info),
            kv_event_sources_json=json.dumps(self.api.engine.core_mgr.kv_event_sources),
        )


def _router_hash_block_size(engine) -> int:
    """The block size of the chain `ship_prompt_hash_chain` ships for this engine,
    which is the one a Session's client may hash for it; 0 when it ships none."""
    if not (envs.ATOM_FRONTEND_PREFIX_HASH and envs.ATOM_GRPC_ROUTER_PREFIX_HASH):
        return 0
    return int(getattr(engine.io_processor, "prefix_hash_block_size", 0) or 0)


def _reads_packed_ints(context) -> bool:
    """Whether the Session's client reads packed int lists, as its call's metadata
    says, and this server sends them."""
    if not envs.ATOM_GRPC_PACKED_INT_LISTS:
        return False
    metadata = tuple(context.invocation_metadata() or ())
    return (frames.PACKED_INTS_METADATA, "1") in metadata


def _reads_prefill_pull(context) -> bool:
    """Whether the Session's client reads PrefillPull, as its call's metadata says,
    and this server's ranks report what they can take (ATOM_PREFILL_PULL)."""
    if not envs.ATOM_PREFILL_PULL:
        return False
    metadata = tuple(context.invocation_metadata() or ())
    return (frames.PREFILL_PULL_METADATA, "1") in metadata


def _with_chain(prompt, chain):
    """`prompt` with the block hashes its Session client sent, for `preprocess` to
    ship in place of hashing it: only when they were hashed from these ids (the
    fingerprint; xxh64 of the id bytes, the GIL released). Their block size and seed
    are checked where they are shipped, and the engine checks sampled links."""
    if chain is None:
        return prompt
    if xxhash.xxh64_intdigest(memoryview(prompt)) != chain.fingerprint:
        logger.warning("[grpc] prompt_hash_chain is not of its prompt: hashing here")
        return prompt
    return PrefixEncoding(prompt, chain.block_hashes)


def _preprocess(io_processor, chain, prompt, *args, **kwargs):
    """`io_processor.preprocess` of a Session request's `prompt`, with the `chain`
    its client sent; run on the executor, where the chain's fingerprint is checked."""
    return io_processor.preprocess(_with_chain(prompt, chain), *args, **kwargs)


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
    if envs.ATOM_PREFILL_PULL:
        # A rank's report, on CoreManager's output thread: the Sessions pass it on.
        core_mgr._pull_notify_fn = partial(servicer.sessions.notice, loop)

    def stop() -> None:
        """Refuses new calls and ends the running ones, their seqs aborted; run before
        the engine closes, which would leave them waiting forever."""
        if envs.ATOM_PREFILL_PULL:
            core_mgr._pull_notify_fn = None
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
    # A client may ping a connection that carries no data: atomesh's does every 30 s,
    # while a Session's requests wait on a long prefill or a rail's first registration,
    # and while it has no call open at all. gRPC core's server defaults allow such a
    # ping every 5 minutes, and none without a call, and answer the third one out of
    # order with GOAWAY "too_many_pings", which ends every call on the connection: the
    # Session and all its requests. A client pinging faster than the interval is
    # still disconnected (the default two strikes).
    options += [
        ("grpc.http2.min_ping_interval_without_data_ms", MIN_PING_INTERVAL_MS),
        ("grpc.keepalive_permit_without_calls", 1),
    ]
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
