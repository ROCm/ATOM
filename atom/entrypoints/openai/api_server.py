# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""
ATOM OpenAI-compatible API Server.

FastAPI-based server implementing OpenAI-compatible endpoints for chat
completions and text completions, with reasoning content separation for
thinking models (Kimi-K2, DeepSeek-R1, Qwen3, etc.).

Usage:
    python -m atom.entrypoints.openai_server --model <model> [options]
"""

if __name__ == "__main__":
    from atom.process_env import setup_api_server_metrics

    setup_api_server_metrics()

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from asyncio import AbstractEventLoop
from collections.abc import AsyncGenerator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from transformers import AutoProcessor, AutoTokenizer

from atom import SamplingParams
from atom.entrypoints.chat_utils import has_multimodal_content, parse_chat_messages
from atom.kv_transfer.disaggregation.chunked_prefill import chunked_topology_supported
from atom.kv_transfer.disaggregation.mooncake.early_answer import (
    EarlyAnswerListener,
    early_answer_address,
)
from atom.kv_transfer.disaggregation.mooncake.endpoint import (
    DEFAULT_HANDSHAKE_PORT,
    producer_endpoint,
)
from atom.model_engine.arg_utils import EngineArgs
from atom.model_engine.llm_engine import load_tokenizer
from atom.model_engine.per_request_state import STATE_MODEL_TYPES
from atom.model_engine.request import RequestOutput
from atom.model_engine.segment_tokenizer import PrefixEncoding
from atom.model_engine.sequence import (
    PD_RESUME,
    PD_RESUME_OUTPUT_IDS,
    PD_RESUME_TEXT_TOKENS,
    PD_STREAM,
    leaves_media_on_prefill,
    new_token_ids,
)
from atom.model_loader.weight_cache import session as weight_session
from atom.multimodal.processing import prepare_multimodal_inputs
from atom.multimodal.registry import get_native_multimodal_processor
from atom.observability.tracing import TraceMiddleware, set_request_id
from atom.observability.tracing import initialize as initialize_tracing
from atom.observability.tracing import shutdown as shutdown_tracing
from atom.process_env import scoped_env
from atom.sampling_params import RequiredChannel
from atom.structured_output import is_structured
from atom.structured_output.validation import (
    configure_request,
    configure_tool_call_grammar,
    declared_tool_names,
    schema_from_format,
    strict_tool_schemas,
    structured_response_channel,
    validate_chat_stream,
    validate_output,
    validate_responses_output,
    validate_tool_calls,
)
from atom.utils import envs
from atom.utils.arg_parser import FlexibleArgumentParser
from atom.utils.gc_utils import (
    arm_reclaim_watch,
    freeze_gc_heap,
    gc_census,
    maybe_attach_gc_debug_callback,
    reclaim_watch,
    tune_gc,
)

from .api_compatibility import api_compatibility_for
from .chat_encoders import (
    apply_chat_template,
    chat_template_source,
    load_custom_message_encoder,
    render_probe_prompt,
    resolve_reasoning_toggle,
    template_needs_tool_call_argument_strings,
    template_takes_mid_system,
)
from .fim import FimFormat, resolve_fim_format
from .images import check_chat_images, load_chat_images
from .logprobs import LogprobCollector, TokenBytes
from .metrics_setup import create_metrics_exporter
from .prefix_completion import continue_prompt, take_assistant_prefix
from .protocol import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    BetaChatCompletionRequest,
    BetaCompletionRequest,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    ModelCard,
    ModelList,
    ServerAborted,
    check_media_handoff,
    ended_by_stop,
    raise_for_server_abort,
    validate_max_tokens,
)
from .reasoning import (
    ReasoningChannel,
    prompt_starts_in_reasoning,
    prompt_tokens_start_in_reasoning,
    template_opens_reasoning_implicitly,
    thinking_switched_off,
)
from .reasoning_controls import (
    CHAT_REASONING_RULES,
    RESPONSES_REASONING_RULES,
    apply_reasoning_controls,
    resolve_reasoning_controls,
)
from .reasoning_dialects import resolve_dialect
from .request_timing import (
    RequestTimingMiddleware,
    get_stream_timing,
    has_generated_output,
    record_nonstream_first_token,
    skip_first_token,
)
from .serving_anthropic import (
    AnthropicBlocks,
    AnthropicMessagesRequest,
    anthropic_context_length_message,
    anthropic_to_openai_messages,
    anthropic_to_openai_tools,
    build_anthropic_response,
    completes_a_tool_call,
    fold_mid_system,
    read_whole_blocks,
    stream_failure_frames,
    stream_message_delta,
    stream_message_start,
    stream_message_stop,
    tool_event_frames,
)
from .serving_chat import (
    build_chat_response,
    build_chat_response_multi,
    normalize_chat_tools,
    request_tools,
    resolve_thinking,
    stream_chat_response,
    stream_chat_response_fanout,
    validate_chat_request,
    validate_history_tool_calls,
    validate_stream_options,
    validate_tool_list,
)
from .serving_completion import (
    build_completion_response,
    build_completion_response_multi,
    stream_completion_response,
    stream_completion_response_fanout,
)
from .serving_responses import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ResponsesRequest,
    ResponseStreamEmitter,
    build_responses_response,
    normalize_codex_request,
    responses_to_openai_messages,
    responses_tools_to_openai,
    unsupported_responses_parameter,
)
from .serving_responses import stream_failure_frames as responses_stream_failure_frames
from .sse import event_frame, iter_sse_data
from .streaming_dispatch import (
    SYNTHETIC_TOKEN_TEXT,
    FrameWait,
    StreamBatchDispatcher,
    StreamOutputCollector,
    call_soon_unless_closed,
    enable_delta_reuse,
    oldest_waiting_since,
    prime_resumed,
)
from .tool_parser import (
    ToolCallStreamParser,
    flatten_tool_events,
)
from .tool_parser.registry import (
    TOOL_CALL_PARSER_HELP,
    channel_for_request,
    forbids_tool_calls,
    required_call_channel,
    resolve_tool_call_parser,
    template_keeps_tool_call_arguments,
)

# Configure logging
logger = logging.getLogger("atom")

# Constants
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


# ============================================================================
# Global State
# ============================================================================

engine = None
# `EncoderOnly` under --encoder-only, which builds no engine.
encoder = None
# --accept-ec-transfer-params: a chat request's `ec_transfer_params` names
# where this prefill server reads its image embeddings. Off, they are dropped:
# only a router that runs the encoder (ATOMesh) may set them.
accept_ec_transfer_params = False
_warned_ec_transfer_params = False
tokenizer: AutoTokenizer | None = None
# The tool-call format this model emits, resolved once at startup from its
# chat template. `None` means none was recognised and tool calls, if any, are
# delivered as plain text -- said out loud at startup, never discovered here.
tool_call_parser_cls: type | None = None
# Whether history tool-call argument strings reach the template as sent. Read
# off the chat template at startup (Kimi-K3 renders them verbatim; DeepSeek-R1/V3
# concatenate them), not off --tool-call-parser.
preserve_tool_call_arguments: bool = False
# The channel `tool_choice="required"` holds output to in that format, derived
# with it at startup; None where the format defines none (all but Kimi-K3).
required_tool_channel: RequiredChannel | None = None
# Whether this model's output begins inside the reasoning channel even when
# nothing in the prompt or the output says so -- DeepSeek-R1 closes a block it
# never opens. Read from the chat template at startup, because a single
# response cannot tell you: its first token is already reasoning and reads
# like an answer.
model_starts_in_reasoning: bool = False
reasoning_dialect: Any = None
# (kwarg, off-value) the chat template reads to switch reasoning off, resolved
# at startup by asking it; None when the template offers no such switch.
reasoning_toggle: tuple[str, Any, Any] | None = None
# Whether the chat template takes a system message inside the conversation
# (`template_takes_mid_system`); resolved at startup.
mid_system_supported: bool = True
processor: Any | None = None
model_name: str = ""
default_chat_template_kwargs: dict[str, Any] = {}
custom_message_encoder: Any | None = None
# The model's fill-in-the-middle markers, found in its vocabulary at startup;
# None when it has none and /beta/completions cannot honour a `suffix`.
fim_format: FimFormat | None = None
_seq_id_to_request_id: dict[int, str] = {}
_stream_loops: dict[str, AbstractEventLoop] = {}
_request_start_times: dict[str, float] = {}
_request_logger: logging.Logger | None = None
_stream_batch_dispatcher: StreamBatchDispatcher | None = None
# --api-server-count > 1. In a front-end worker: the hub's admin Unix socket,
# where everything but the inference routes is answered. In the hub: the
# FrontendHub that feeds the workers' requests to the engine.
_frontend_hub_uds: str | None = None
_frontend_hub = None
# In a front-end worker: (FrontendStatsBoard, worker index), published on the
# metrics cadence so the hub's /metrics covers this process too.
_frontend_stats = None
# `SYNTHETIC_TOKEN_TEXT` while a run's own text is meaningless, None otherwise.
# One switch for both delivery modes: they decode in different places, and a
# response that read differently depending on `stream` is the asymmetry the
# reasoning and tool-call readers were unified to remove.
synthetic_token_text: str | None = None
# With --grpc-port: stops the gRPC server, ending its calls; lifespan runs it.
_stop_grpc_server: Callable[[], None] | None = None


def delivered_text(token_ids) -> str:
    """The text a non-streaming response carries for these tokens.

    Decoded even when the answer is thrown away: the runs that stand their text
    in are measuring throughput, and skipping the work the measured server does
    would flatter it. The streaming half of this lives in
    `IncrementalStreamDetokenizer.update`.
    """
    decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    if synthetic_token_text is None:
        return decoded
    return synthetic_token_text * len(token_ids)


def reasoning_channel(
    prompt_opens: bool, *, template_kwargs: dict[str, Any] | None
) -> ReasoningChannel:
    """How to read this request's reasoning channel.

    One place, because it is one answer and both endpoints and both delivery
    modes need the same one. The dialect is the model's, resolved at startup;
    what varies per request is whether the output begins inside the channel.

    The render is why that is not just the model-level fact. A prompt that
    switched reasoning off does not open the channel, and
    `model_starts_in_reasoning` -- which describes the template with reasoning
    *on* -- was OR-ed in regardless, so on a model that begins inside the
    channel implicitly an ordinary answer came back entirely as
    `reasoning_content` with `content` empty.

    ``template_kwargs``, not the request's own `thinking`: the server's
    defaults and the client's `chat_template_kwargs` switch it too, and only
    the merged dict has all three. Reasoning that was asked not to happen and
    happened anyway is still reasoning -- `anthropic_drop_reasoning` exists to
    withhold it, and it can only withhold what was separated.
    """
    switched_off = thinking_switched_off(template_kwargs, reasoning_toggle)
    return ReasoningChannel(
        dialect=reasoning_dialect,
        starts_open=prompt_opens or (model_starts_in_reasoning and not switched_off),
    )


def anthropic_thinking_enabled(request: Any) -> bool:
    """Did this request ask for a reasoning channel?

    `thinking` is absent on most requests and `{"type": "disabled"}` is the
    spelling for switching it off, which is a non-empty dict and therefore
    truthy -- so `bool(request.thinking)` read the standard off-switch as on.
    """
    thinking = getattr(request, "thinking", None) or {}
    return bool(thinking) and thinking.get("type") != "disabled"


def anthropic_template_kwargs(
    request: Any, toggle: tuple[str, Any, Any] | None
) -> dict:
    """How `thinking` reaches the model: by not asking it to think.

    `thinking: disabled` is answered where the answer costs nothing -- in the
    prompt. The chat template's own switch is set, so the model emits no
    reasoning, so there is none to separate, none to discard, and none for the
    tool parser to misread. This is what SGLang does with the same field and
    what vLLM gets structurally by having no such field at all.

    Everything downstream is then unconditional, which is the point. Three
    attempts to handle an unwanted chain of thought *after* generating it each
    broke something else: discarding it returned an empty message, relabelling
    it as `text` handed the client the thing it declined, and declining to
    separate it fed a chain of thought to the tool parser, which read one
    model's musing about `<function=NAME>` as a call to a tool named `NAME`.
    The reasoning that is never produced needs none of that.

    Only when the field is actually present, which is also what SGLang keys
    on. Anthropic's default is thinking-off, but reading an absent field as
    "switch this model's reasoning off" would silently change what every
    existing caller gets back from a reasoning model. Absent means unstated,
    and unstated leaves the model's own default alone.

    Both directions go through the resolved toggle. Writing a hardcoded
    `thinking=True` for the on direction is a no-op on any template that reads
    another name -- the whole Qwen family -- so an explicit opt-in was
    discarded silently against a server default of off.

    ``toggle`` is ``None`` for a model whose template has no switch. There is
    then nothing to put in the prompt and `anthropic_drop_reasoning` takes
    over.
    """
    if getattr(request, "thinking", None) is None:
        return {}
    if toggle is None:
        return {}
    name, off_value, on_value = toggle
    return {name: on_value if anthropic_thinking_enabled(request) else off_value}


def anthropic_drop_reasoning(request: Any) -> bool:
    """Must this response's reasoning be withheld from the client?

    Whenever the request did not ask for it. Answering in the prompt is
    strictly better and `anthropic_template_kwargs` does it wherever it can,
    but that only reaches models whose template has a switch -- and it only
    reaches the ones that *asked*, since an absent field leaves the model's
    default alone. This is everything else.

    Withheld, not left unseparated: the reasoning still goes through the
    reasoning filter, so the tool parser never sees a model musing about
    `<function=NAME>` and calls a tool named `NAME`. Only the `thinking`
    blocks are dropped. A response that was *nothing but* reasoning then ends
    on an empty text block, which is the honest answer to "do not think" --
    the previous three attempts to fix this downstream all failed by trying to
    salvage content out of it.

    Absent counts as off *here*, and that is deliberately not what the
    prompt-level answer does. The two are different questions. What to put in
    the prompt is about the model's own default, and overriding a default
    nobody asked about would change what every existing caller gets from a
    reasoning model. What to put in the *response* is about this protocol's
    default, and Anthropic's is thinking-off: a client that never sends the
    field has no reason to expect `thinking` blocks, and one that validates
    block types or verifies the signature rejects them. Reading absent as
    "show it" sent a random-signature `thinking` block to every Claude Code
    and Anthropic-SDK caller talking to a Qwen3 or DeepSeek deployment.

    Separated either way -- only whether the client is *shown* it is decided
    here. That is what keeps a chain of thought out of the tool parser, which
    is a second reader of the same text.
    """
    return not anthropic_thinking_enabled(request)


# The engine's `leave_reason` in Anthropic's vocabulary. The scheduler emits
# exactly eight shapes; the three here line up by name, `stop_<token_id>` is
# handled below, `aborted` / `unschedulable: ...` / "" have no counterpart
# in Anthropic's vocabulary and keep the default, and `server_abort: ...` (a
# request the server ended itself) is answered as an error before this.
_ANTHROPIC_STOP_REASON = {
    "eos": "end_turn",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
}


def anthropic_stop_reason_with_calls(finish_reason: Any, has_calls: bool) -> str:
    """`max_tokens` outranks `tool_use`, for the reason `length` outranks
    `tool_calls` on the other endpoint (see
    :func:`~.protocol.openai_stop_reason_with_calls`): only one of the two is a
    warning, and a response cut off mid-call parses to a call with a silently
    truncated argument value."""
    reason = anthropic_stop_reason(finish_reason)
    if reason == "max_tokens":
        return reason
    return "tool_use" if has_calls else reason


def anthropic_stop_reason(finish_reason: Any) -> str:
    """The engine's leave reason as Anthropic spells it.

    Not routed through `protocol.openai_stop_reason`: that maps into OpenAI's
    vocabulary (`stop` / `length`), which shares no member with the keys here,
    so chaining them would send every reason to the default.

    `stop_<token_id>` is *not* `stop_sequence`, though it was mapped to it.
    The two come from different branches of the scheduler and mean opposite
    things: `stop_sequence` is one of the client's own `stop_sequences`
    matching, and Anthropic pairs it with the matched string in the response;
    `stop_<id>` is a model end-of-turn token from `stop_token_ids` firing,
    which is an ordinary `end_turn`.

    `stop_token_ids` is `generation_config.eos_token_id` minus the single
    `tokenizer.eos_token_id`, so any model declaring more than one EOS reaches
    this branch in normal operation -- Qwen3, Qwen3.5, gpt-oss.
    """
    reason = finish_reason or ""
    if reason.startswith("stop_") and reason != "stop_sequence":
        return "end_turn"
    return _ANTHROPIC_STOP_REASON.get(reason, "end_turn")


# Anthropic's own keepalive. Sent in place of a reasoning segment the request
# asked not to see: the bytes are being generated either way, and with nothing
# going out the socket is silent for the whole chain of thought -- on an
# R1-shaped 5019-character trace the first client-visible frame arrived after
# 5016 of them. Long enough to trip proxy and SDK idle-read timeouts, and the
# stall watchdog can only report it, not prevent it.
_ANTHROPIC_PING_FRAME = event_frame("ping", {"type": "ping"})
# Paced by the clock, not by the model: one ping per dropped reasoning
# *segment* is one per engine chunk, i.e. O(reasoning tokens) socket writes of
# 35 discarded bytes. The keepalive only has to beat proxy and SDK idle-read
# timeouts, which are tens of seconds.
_ANTHROPIC_PING_INTERVAL_SECONDS = 5.0
_metrics_exporter, _request_metrics, _stream_metrics = create_metrics_exporter()
_background_tasks: list[asyncio.Task] = []
# The watch compares two `gc.get_stats()` reads against something that moves on
# the scale of minutes, so it has no reason to ride the metrics cadence.
_GC_WATCH_INTERVAL_SECONDS = 60.0

# Not the default pool: that one runs every request's prompt preprocessing, so
# a curl loop against `/debug/gc_census` would fill it with heap walks and block
# admission. One worker is also the single-flight -- each walk pins a gen-2
# snapshot. Starts no thread until first submit, and is never shut down: the
# interpreter joins it at exit, while a per-app teardown would leave the
# endpoint dead if the app ever restarted in-process.
_gc_census_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gc-census")


def _get_dp_session_affinity_ids(
    raw_request: Request | None,
) -> tuple[str | None, str | None]:
    """Extract AIPerf session lineage for CoreManager's DPA router.

    AIPerf keeps ``X-Correlation-ID`` stable across the turns of one session.
    When its Dynamo-affinity header option is enabled it also sends the parent
    session ID for forked agent trees. CoreManager retains that lineage for
    observability but deliberately assigns each child correlation ID its own
    strict cache owner, matching SGLang's agentic routing. The MLPerf Endpoints
    agentic client instead sends ``X-Session-ID`` on every turn of a
    conversation. Clients without a session header retain normal DP load
    balancing.
    """
    if os.environ.get("ATOM_DP_SESSION_AFFINITY", "0").lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return None, None
    if raw_request is None:
        return None, None

    session_id = (
        raw_request.headers.get("x-dynamo-session-id")
        or raw_request.headers.get("x-session-id")
        or raw_request.headers.get("x-correlation-id")
    )
    parent_id = raw_request.headers.get("x-dynamo-parent-session-id")
    return session_id, parent_id


# ============================================================================
# Request/Response Logging
# ============================================================================


def _log_request_event(event_type: str, request_id: str, data: Any) -> None:
    """Write a JSONL entry to the request log file (if enabled)."""
    if _request_logger is None:
        return
    entry = {
        "timestamp": time.time(),
        "request_id": request_id,
        "type": event_type,
        "data": data,
    }
    _request_logger.info(json.dumps(entry, default=str))


def _log_request_model(event_type: str, request_id: str, model: Any) -> None:
    """:func:`_log_request_event` for a pydantic model, dumped only if logged.

    The guard in `_log_request_event` is in the callee, so
    ``_log_request_event("request", rid, request.model_dump())`` builds the
    dump before the call can decline it: every message and every tool schema
    serialised on the event loop and thrown away, on every request, with
    request logging off. Measured 20-26 us on an agent-shaped request against
    0.07 us for the guard.

    The client stream wrapper also skips parsing when no observer needs it.
    """
    if _request_logger is None:
        return
    _log_request_event(event_type, request_id, model.model_dump())


async def _client_stream(
    gen: AsyncGenerator[str, None], request_id: str
) -> AsyncGenerator[str, None]:
    """Every SSE frame on its way to the client: logged, and timed.

    The last point a frame passes through before uvicorn writes it, which is
    why the silence watchdog lives here rather than at the collector it
    started at. Between the collector and this line sit the reasoning
    channel's read-ahead and the tool-call format's, and while either
    withholds, the collector keeps waking on schedule -- so the gauge read
    zero for exactly the stall it exists to report.

    Wrapping every streaming response and not two of the three: this was
    `_logged_stream`, and the Anthropic endpoint never used it. A watchdog
    with an endpoint-shaped hole in it is worse than none, because the zero it
    reports looks like an answer.
    """
    # StreamingResponse sends its headers before iterating this generator, so
    # the middleware has already marked whether this response is eligible.
    timing = get_stream_timing()
    it = gen.__aiter__()
    delivered = False
    while True:
        # The first wait is the queue, not silence: every generator awaits the
        # collector before its opening frame.
        with FrameWait(request_id, armed=delivered):
            try:
                chunk = await it.__anext__()
            except StopAsyncIteration:
                return
        delivered = True
        # Parse each complete local frame once for both logging and TTFT.
        # After first output (or a terminal event), logging alone needs parsing.
        if timing is not None or _request_logger is not None:
            for data in iter_sse_data(chunk):
                if data == "[DONE]":
                    timing = None
                    _log_request_event("stream_done", request_id, None)
                else:
                    try:
                        payload = json.loads(data)
                    except ValueError:
                        # Diagnostics must not swallow malformed output.
                        _log_request_event("stream_chunk_unparsed", request_id, data)
                        continue
                    _log_request_event("stream_chunk", request_id, payload)
                    if timing is not None:
                        if isinstance(payload, dict) and (
                            "error" in payload or payload.get("type") == "error"
                        ):
                            timing = None
                        elif has_generated_output(payload):
                            timing.first_output(streaming=True)
                            timing = None
                if timing is None and _request_logger is None:
                    break
        yield chunk


# ============================================================================
# Engine Interface
# ============================================================================


def _build_sampling_params(
    temperature: float,
    max_tokens: int,
    stop_strings: list[str] | None,
    ignore_eos: bool,
    top_k: int = -1,
    top_p: float = 1.0,
    n: int = 1,
    required_channel: RequiredChannel | None = None,
    max_tokens_is_default: bool = False,
    logprobs: bool = False,
    top_logprobs: int = 0,
) -> SamplingParams:
    from .model_capabilities import deployment_metadata

    output_limit = deployment_metadata(
        _get_engine_config(), custom_message_encoder
    ).get("max_output_tokens")
    if output_limit is not None and max_tokens > output_limit:
        if max_tokens_is_default:
            max_tokens = output_limit
        else:
            raise ValueError(
                f"max_tokens must be <= {output_limit} for this deployment"
            )
    return SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_tokens=max_tokens,
        max_tokens_is_default=max_tokens_is_default,
        stop_strings=stop_strings,
        ignore_eos=ignore_eos,
        n=n,
        required_channel=required_channel,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
    )


def _coerce_n(requested_n: int | None, temperature: float | None) -> int:
    """Return an effective ``n`` for a request.

    * ``None``/``<1`` coerce to ``1`` (matches OpenAI default).
    * ``n > 1`` combined with greedy sampling (``temperature <= 0``) is
      collapsed to ``1`` because all siblings would produce identical
      outputs — other runtimes (vLLM, TGI) silently do the same, and it
      avoids wasting KV cache on duplicate decodes.
    """
    n = requested_n if requested_n is not None else 1
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 1
    n = max(n, 1)
    if n > 1 and (temperature is None or temperature <= 0.0):
        logger.info(
            "n=%s requested with temperature=%s; collapsing to n=1 because "
            "greedy sampling would produce identical siblings.",
            n,
            temperature,
        )
        n = 1
    return n


def request_sampling_params(
    request: ChatCompletionRequest | CompletionRequest, **chat_fields
) -> SamplingParams:
    """The SamplingParams the completions and chat routes admit `request` with: its
    sampling fields, with the request model's defaults, and its effective n.
    `chat_fields` are the ones only the chat route sets."""
    return _build_sampling_params(
        temperature=request.temperature,
        # 0 (only /beta/completions takes it) is answered without the engine.
        max_tokens=max(request.get_max_tokens(), 1),
        max_tokens_is_default=not any(
            name in request.model_fields_set and getattr(request, name) is not None
            for name in ("max_tokens", "max_completion_tokens")
        ),
        stop_strings=request.stop,
        ignore_eos=request.ignore_eos,
        top_k=request.top_k,
        top_p=request.top_p,
        n=_coerce_n(request.n, request.temperature),
        **chat_fields,
    )


def chat_required_channel(tool_choice, tools: list, template_kwargs: dict):
    """A chat's tool_choice checked against its thinking, where the deployment's
    encoder refuses forced tools while thinking, and the tool-call channel a
    required choice holds the reply to."""
    compatibility = api_compatibility_for(custom_message_encoder)
    if not compatibility.chat_forced_tools_with_thinking:
        compatibility.validate_chat_tool_choice(
            tool_choice, thinking_enabled=_effective_thinking_enabled(template_kwargs)
        )
    return channel_for_request(required_tool_channel, tool_choice, tools)


class ContextLengthError(ValueError):
    """A request that does not fit the context: a 400, which an endpoint may
    word in its own API's terms from the counts."""

    def __init__(self, message: str, prompt_tokens: int, max_tokens: int, limit: int):
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.limit = limit


def _validate_context_length(
    num_prompt_tokens: int,
    max_tokens: int,
    max_model_len: int | None,
) -> None:
    if max_model_len is None:
        return

    requested_output_tokens = max(0, int(max_tokens or 0))
    total_tokens = int(num_prompt_tokens) + requested_output_tokens
    if total_tokens <= int(max_model_len):
        return

    raise ContextLengthError(
        f"This model's maximum context length is {max_model_len} tokens. "
        f"However, you requested {requested_output_tokens} output tokens and "
        f"your prompt contains at least {num_prompt_tokens} input tokens, for "
        f"a total of at least {total_tokens} tokens. Please reduce the length "
        f"of the input prompt or the number of requested output tokens.",
        int(num_prompt_tokens),
        requested_output_tokens,
        int(max_model_len),
    )


def _get_engine_config():
    if encoder is not None:
        return encoder.config
    config = getattr(engine, "config", None)
    if config is None:
        config = getattr(getattr(engine, "io_processor", None), "config", None)
    return config


def _get_engine_max_model_len() -> int | None:
    return getattr(_get_engine_config(), "max_model_len", None)


def _get_engine_max_pool_tokens() -> int | None:
    """Longest prompt the KV pool can hold, as each engine rank reported it.

    None before the engine is up, or on a manager that never learned it, in
    which case the scheduler remains the only enforcer.
    """
    return getattr(getattr(engine, "core_mgr", None), "max_pool_tokens", None)


def _validate_pool_capacity(
    num_prompt_tokens: int, max_pool_tokens: int | None
) -> None:
    """Refuse a prompt whose KV cannot fit even a completely empty pool.

    `max_model_len` is a declared limit; this is a physical one, since the pool
    is sized from whatever device memory is free once the weights are loaded, so
    on a tight pool it binds first. The scheduler checks it too, but only once
    the request reaches the engine — by then the client holds a response it will
    never be answered on, so the request has to be turned away here instead.
    """
    if max_pool_tokens is None or int(num_prompt_tokens) <= int(max_pool_tokens):
        return

    raise ContextLengthError(
        f"This server's KV cache holds at most {max_pool_tokens} tokens for a "
        f"single request, and your prompt contains at least {num_prompt_tokens} "
        f"input tokens. Please shorten the prompt, or restart the server with a "
        f"higher --gpu-memory-utilization to enlarge the cache.",
        int(num_prompt_tokens),
        0,
        # The prompt alone is too long: a limit it fills.
        int(max_pool_tokens) + 1,
    )


def _validate_sequence_context_length(seq, sampling_params=None) -> None:
    limit = _get_engine_max_model_len()
    pool = _get_engine_max_pool_tokens()
    # The tighter limit answers first. A pool smaller than the context refuses
    # a prompt it cannot hold whatever max_tokens is; a pool at least as large
    # never binds once the context check passes.
    if pool is not None and (limit is None or pool < limit):
        _validate_pool_capacity(seq.num_prompt_tokens, pool)
    if getattr(sampling_params, "max_tokens_is_default", False) and limit is not None:
        remaining = limit - seq.num_prompt_tokens
        if remaining <= 0:
            raise ContextLengthError(
                "The prompt leaves no context space for output tokens",
                seq.num_prompt_tokens,
                0,
                limit,
            )
        seq.max_tokens = min(seq.max_tokens, remaining)
    _validate_context_length(seq.num_prompt_tokens, seq.max_tokens, limit)


def _has_multimodal_content(messages: list[Any]) -> bool:
    return has_multimodal_content(
        [{"content": message.content} for message in messages]
    )


def _get_multimodal_processor():
    global processor
    if processor is None:
        logger.info(f"Loading multimodal processor from {model_name}...")
        processor = get_native_multimodal_processor(
            _get_engine_config(), tokenizer, custom_message_encoder
        )
        if processor is None:
            # The checkpoint path: model_name may be --served-model-name.
            processor = AutoProcessor.from_pretrained(
                _get_engine_config().model, trust_remote_code=True
            )
            # A checkpoint that ships its template for the tokenizer only
            # (MiniMax-M3.1) renders with the server's, --chat-template included.
            if processor.chat_template is None:
                processor.chat_template = tokenizer.chat_template
    return processor


def _prepare_multimodal_inputs(
    messages: list[Any],
    chat_template_kwargs: dict[str, Any],
    tools: Any = None,
) -> tuple[list[int], dict[str, Any]]:
    # The images arrive decoded: the processor's media loader reads any
    # source it is given, server paths included.
    conversation, media = parse_chat_messages(
        load_chat_images(
            [
                {
                    **message.to_template_dict(
                        preserve_tool_call_arguments=preserve_tool_call_arguments
                    ),
                    "content": message.content,
                }
                for message in messages
            ]
        )
    )
    return prepare_multimodal_inputs(
        _get_engine_config(),
        _get_multimodal_processor(),
        conversation,
        media,
        chat_template_kwargs,
        tools=tools,
    )


# ── Batched stream dispatch ──────────────────────────────────────────────


def _build_stream_chunk(request_output: RequestOutput, request_id: str) -> dict:
    """Build a raw chunk; detokenization happens once in the batch dispatcher."""
    started_at = _request_start_times.get(request_id)
    chunk_data = {
        "token_ids": request_output.output_tokens,
        "finished": request_output.finished,
        "finish_reason": request_output.finish_reason,
        "finished_at": time.time(),
        "started_at": started_at,
        "num_cached_tokens": getattr(request_output, "num_cached_tokens", 0),
    }
    if request_output.logprobs is not None:
        chunk_data["logprobs"] = request_output.logprobs
    if getattr(request_output, "kv_transfer_params_output", None):
        chunk_data["kv_transfer_params"] = request_output.kv_transfer_params_output
    return chunk_data


def _send_stream_chunk_direct(
    request_output: RequestOutput,
    request_id: str,
    stream_collector: StreamOutputCollector,
    loop: AbstractEventLoop,
    state: Any,
) -> None:
    """Buffer a single-request chunk for this engine step."""
    assert _stream_batch_dispatcher is not None
    _stream_batch_dispatcher.enqueue(
        loop=loop,
        collector=stream_collector,
        state=state,
        chunk=_build_stream_chunk(request_output, request_id),
    )


def flush_stream_batch() -> None:
    """Flush this output thread's engine-step batch to the stream collectors."""
    if _stream_batch_dispatcher is not None:
        _stream_batch_dispatcher.flush()


def _send_stream_chunk_tagged(
    request_output: RequestOutput,
    request_id: str,
    sibling_index: int,
    stream_collector: StreamOutputCollector,
    loop: AbstractEventLoop,
    state: Any,
) -> None:
    """Variant of :func:`_send_stream_chunk_direct` for fan-out siblings.

    Pushes ``(sibling_index, chunk_data)`` tuples into a single shared
    collector so the merge-stream consumer in :mod:`serving_chat` /
    :mod:`serving_completion` can demultiplex by index. The collector folds
    per tag, so a lagging consumer never mixes two siblings' deltas.

    This path serves ``SamplingParams.n > 1`` by tagging each sibling's chunks
    so the shared stream consumer can merge them in order.
    """
    assert _stream_batch_dispatcher is not None
    _stream_batch_dispatcher.enqueue(
        loop=loop,
        collector=stream_collector,
        state=state,
        chunk=_build_stream_chunk(request_output, request_id),
        tag=sibling_index,
    )


async def _preprocess_off_loop(do_preprocess):
    """`do_preprocess()` on the default executor. A cancel cannot stop it, so the
    seqs it goes on to make are dropped once made."""
    preprocessing = asyncio.get_running_loop().run_in_executor(None, do_preprocess)
    try:
        return await asyncio.shield(preprocessing)
    except asyncio.CancelledError:
        preprocessing.add_done_callback(_drop_preprocessed)
        raise


def _drop_preprocessed(preprocessing: asyncio.Future) -> None:
    if preprocessing.cancelled() or preprocessing.exception() is not None:
        return
    made = preprocessing.result()
    for seq in made if isinstance(made, list) else (made,):
        _seq_id_to_request_id.pop(seq.id, None)
        engine.io_processor.requests.pop(seq.id, None)


def _abort_submitted(seqs) -> None:
    """Ends `seqs` after a failed or cancelled submission, which may have
    dispatched some of them (one rank's send succeeding before another's fails)."""
    for seq in seqs:
        try:  # the submission's own error is the one to raise
            engine.core_mgr.abort_request(seq.id)
        except Exception:
            logger.debug("abort_request failed on teardown", exc_info=True)
        engine.io_processor.requests.pop(seq.id, None)
        _seq_id_to_request_id.pop(seq.id, None)


async def _submit_engine_requests(seqs):
    if _recent_prompts is not None:  # a parallel switch server's warm-up list
        for seq in seqs:
            _recent_prompts.record(seq.prompt_token_ids)
    if not any(is_structured(seq) for seq in seqs):
        try:
            engine.core_mgr.add_request(seqs)
        except BaseException:
            _abort_submitted(seqs)
            raise
        return
    # Admission RPCs must not block the API event loop. If the client cancels,
    # settle the in-flight submission before aborting so it cannot enqueue later.
    # A Future, as to_thread runs it: asyncio.run's teardown cancels only Tasks.
    submit = partial(contextvars.copy_context().run, engine.core_mgr.add_request)
    submission = asyncio.get_running_loop().run_in_executor(None, submit, seqs)
    try:
        await asyncio.shield(submission)
    except BaseException:
        try:
            while not submission.done():  # a repeated cancel (shutdown) waits too
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait((submission,))
            await submission
        finally:
            _abort_submitted(seqs)
        raise


class _TokenTiming:
    """A seq's ttft, tpot and latency as the HTTP usage reports them, from when the
    engine delivered each of its outputs."""

    def __init__(self, started_at: float):
        self.started_at = started_at
        self.first_token_at: float | None = None
        self.last_token_at: float | None = None
        self.num_tokens = 0

    def add(self, num_tokens: int, delivered_at: float) -> bool:
        """Counts `num_tokens` delivered at `delivered_at`; True for the first ones."""
        if not num_tokens:
            return False
        first = self.first_token_at is None
        if first:
            self.first_token_at = delivered_at
        self.last_token_at = delivered_at
        self.num_tokens += num_tokens
        return first

    def usage(self, finished_at: float) -> dict[str, float]:
        ttft = tpot = 0.0
        if self.first_token_at is not None:
            ttft = self.first_token_at - self.started_at
            if self.num_tokens > 1:
                tokens_after_first = self.num_tokens - 1
                tpot = (self.last_token_at - self.first_token_at) / tokens_after_first
        return {"ttft": ttft, "tpot": tpot, "latency": finished_at - self.started_at}


# ---------------------------------------------------------------------------
# P/D early handoff, negotiated per request.
# ---------------------------------------------------------------------------
# P offers it in /kv_transfer_info (`early_handoff`), D declares what it can
# receive (`chunked_receive`), and the router asks P for it per request
# (`kv_transfer_params.early_handoff`) only for a compatible pair. P then
# answers when its scheduler first schedules the request's prefill (the
# Mooncake scheduler connector says when, over `early_answer`): an NDJSON body
# whose line 1 is the usual prefill response with chunked-transfer metadata
# and whose line 2 is written when the prefill ends, so the router holds P's
# load for the whole prefill and sees a P failure after the early answer.
EARLY_HANDOFF_HEADER = "x-atom-pd-early-handoff"
EARLY_HANDOFF_DONE_KEY = "atom_pd_prefill_done"
# Wire version of `early_handoff` / `chunked_receive`.
EARLY_HANDOFF_VERSION = 1
_early_handoff_endpoint_cache: list[dict[str, Any] | None] = []
_early_answer_listener: list[EarlyAnswerListener] = []
_early_answer_listener_lock = threading.Lock()
# The token-queue item `_early_answers` posts when P schedules the request.
_EARLY_SCHEDULED = "pd_early_scheduled"


def _mooncake_connector(cfg, role: str) -> dict[str, Any] | None:
    """This server's Mooncake connector config of `role`, or None."""
    from atom.kv_transfer.disaggregation.pd_producer import iter_connector_configs

    for sub, _ in iter_connector_configs(cfg.kv_transfer_config or {}):
        if (
            sub.get("kv_connector") == "mooncake"
            and sub.get("kv_role", "kv_producer") == role
        ):
            return sub
    return None


def _mooncake_producer_endpoint(cfg, sub: dict[str, Any]) -> dict[str, Any]:
    from atom.utils.network import get_ip

    return producer_endpoint(
        host=get_ip(),
        handshake_port=sub.get("handshake_port", DEFAULT_HANDSHAKE_PORT),
        pp_size=cfg.pipeline_parallel_size,
        block_size=cfg.kv_cache_block_size,
        dcp_size=cfg.decode_context_parallel_size,
    )


def _early_handoff_endpoint() -> dict[str, Any] | None:
    """This P's chunked-transfer endpoint when it can answer early, else None:
    flag off, no Mooncake producer, multi-node DP, or a core manager that does
    not learn the DP rank at dispatch (front-end workers, DisaggCoreManager)."""
    if _early_handoff_endpoint_cache:
        return _early_handoff_endpoint_cache[0]
    endpoint = None
    cfg = engine.config
    if (
        envs.ATOM_PD_EARLY_HANDOFF
        and engine.core_mgr.reports_dp_rank
        and not cfg.parallel_config.is_multinode_dp
    ):
        sub = _mooncake_connector(cfg, "kv_producer")
        if sub is not None:
            endpoint = _mooncake_producer_endpoint(cfg, sub)
            endpoint["tp_size"] = cfg.tensor_parallel_size
    _early_handoff_endpoint_cache.append(endpoint)
    return endpoint


def _early_answers() -> EarlyAnswerListener:
    """Where P's scheduler connectors say an early request was scheduled;
    bound on first use (an early request implies `_early_handoff_endpoint`)."""
    if not _early_answer_listener:
        # The HTTP routes' loop and the gRPC server's thread both get here: bound once.
        with _early_answer_listener_lock:
            if not _early_answer_listener:
                sub = _mooncake_connector(engine.config, "kv_producer")
                port = sub.get("handshake_port", DEFAULT_HANDSHAKE_PORT)
                _early_answer_listener.append(
                    EarlyAnswerListener(early_answer_address(port))
                )
    return _early_answer_listener[0]


def chunked_receive_capability(cfg) -> dict[str, Any]:
    """What this server declares it can receive as a chunked-transfer D.

    `accepts` covers the constraints that depend on D alone; the router adds
    the one that depends on the pair (D TP a multiple of P TP). Only the DCP
    clause is shared with the receive's own refusal
    (`_per_request_state_under_dcp`, in `_validate_chunked_receive`); the PP
    rule is checked there in `chunked_topology_supported`'s form and the TP
    rule is restated in the router (`atom.rs`), so those are kept alike by
    hand.
    """
    reason = None
    if _mooncake_connector(cfg, "kv_consumer") is None:
        reason = "no Mooncake consumer connector"
    elif cfg.pipeline_parallel_size != 1:
        reason = "chunked P/D requires D PP=1"
    elif _per_request_state_under_dcp(cfg):
        reason = "chunked P/D does not send per-request state to a DCP decode"
    return {
        "version": EARLY_HANDOFF_VERSION,
        "accepts": reason is None,
        "tp_size": cfg.tensor_parallel_size,
        "pp_size": cfg.pipeline_parallel_size,
        "dcp_size": cfg.decode_context_parallel_size,
        "reason": reason,
    }


def _per_request_state_under_dcp(cfg) -> bool:
    # Not checkable at startup on P: P learns D's DCP only from a request.
    return (
        cfg.decode_context_parallel_size > 1
        and cfg.hf_config.model_type in STATE_MODEL_TYPES
    )


def _early_handoff_params(
    kv_transfer_params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The chunked copy of a prefill leg whose router asked for early handoff,
    or None to answer after the prefill as before."""
    if (
        not kv_transfer_params
        or not kv_transfer_params.get("early_handoff")
        or not kv_transfer_params.get("do_remote_decode")
        or kv_transfer_params.get("do_remote_prefill")
        or kv_transfer_params.get("chunked_transfer")
        or _early_handoff_endpoint() is None
    ):
        return None
    params = {k: v for k, v in kv_transfer_params.items() if k != "early_handoff"}
    params.update(
        chunked_transfer=True,
        transfer_id=f"early-{uuid.uuid4().hex}",
        # Lets the connector allocate before D's write request when P's pool
        # provably keeps room (`_may_allocate_before_d`).
        pd_early_handoff=True,
    )
    return params


def _early_handoff_answer(transfer_id: str, dp_rank: int) -> dict[str, Any]:
    """What the router relays to D: P's endpoint, the transfer and the DP rank
    (`dp_rank`, renamed to `remote_dp_rank` by the relay). No first token: D
    takes it, and the drafts, from the transfer's final handoff."""
    return {
        **_early_handoff_endpoint(),
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "chunked_transfer": True,
        "transfer_id": transfer_id,
        "dp_rank": dp_rank,
    }


def _prefill_succeeded(finish_reason: str | None) -> bool:
    """Whether a finished prefill leg handed its KV off (see
    `produced_no_handoff`, whose leave reason the engine reports)."""
    reason = finish_reason or ""
    return bool(reason) and not (
        reason == "aborted"
        or reason.startswith("unschedulable")
        or reason.endswith("_error")
    )


async def _wait_until_scheduled(seq, token_queue: asyncio.Queue, transfer_id) -> None:
    """Hold the early answer until P's scheduler schedules the request's
    prefill (`_early_answers` posts `_EARLY_SCHEDULED`). A request that ends
    first and handed its KV off was scheduled, its notice still on the way:
    answer it, and line 2 follows at once. One that ends otherwise was never
    prefilled: fail it like a prefill error. The router leaving aborts it."""
    ended = False
    try:
        while True:
            item = await token_queue.get()
            if item.get(_EARLY_SCHEDULED):
                return
            if item.get("finished", False):
                ended = True
                reason = item.get("finish_reason")
                if _prefill_succeeded(reason):
                    token_queue.put_nowait(item)  # line 2's
                    return
                raise RuntimeError(
                    "P/D early handoff: prefill ended before it was scheduled "
                    f"({reason})"
                )
    except BaseException:
        if not ended:
            with contextlib.suppress(Exception):
                engine.core_mgr.abort_request(seq.id)
        engine.io_processor.requests.pop(seq.id, None)
        raise
    finally:
        _early_answers().forget(transfer_id)


class _EarlyPrefill:
    """A prefill whose HTTP answer left when P scheduled it, until the engine
    ends it."""

    def __init__(self, seq, token_queue: asyncio.Queue):
        self.seq = seq
        self.task = asyncio.create_task(self._drain(token_queue))

    async def _drain(self, token_queue: asyncio.Queue) -> dict[str, Any]:
        try:
            while True:
                item = await token_queue.get()
                if item.get("finished", False):
                    reason = item.get("finish_reason")
                    return {"ok": _prefill_succeeded(reason), "finish_reason": reason}
        finally:
            engine.io_processor.requests.pop(self.seq.id, None)

    def abort(self) -> None:
        """The router gave up on this request: stop computing it."""
        if not self.task.done():
            with contextlib.suppress(Exception):
                engine.core_mgr.abort_request(self.seq.id)
            self.task.cancel()


def _nonstream_response(body: dict[str, Any], final_output: dict[str, Any]):
    """The JSON answer, or for an early-handoff prefill the two-line NDJSON
    answer (line 1 now, line 2 when the prefill ends)."""
    early = final_output.get("_early_prefill")
    if early is None:
        return JSONResponse(content=body)

    async def lines():
        try:
            yield json.dumps(body, separators=(",", ":")) + "\n"
            done = await asyncio.shield(early.task)
            yield json.dumps({EARLY_HANDOFF_DONE_KEY: done}) + "\n"
        except BaseException:
            # The router disconnected (D failed, or its client left), or the
            # drain failed: nobody will read this prefill.
            early.abort()
            raise

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        headers={EARLY_HANDOFF_HEADER: "1"},
    )


async def generate_async(
    prompt_or_tokens: str | list[int] | PrefixEncoding,
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None = None,
    data_parallel_rank: int | None = None,
    dp_session_id: str | None = None,
    dp_parent_session_id: str | None = None,
    return_token_ids: bool = False,
    stop_token_sequences: list[list[int]] | None = None,
    decode: bool = True,
) -> AsyncGenerator[dict[str, Any], None]:
    """Generate non-streaming output, optionally echoing local prompt token IDs.
    `decode=False` leaves its text empty: a caller answering token ids."""
    token_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    timing = _TokenTiming(time.time())
    # An array, not a list: this grows for the whole life of the request,
    # and one boxed PyInt per token is what the collector then walks on
    # every pass. It stays an array all the way out -- the dict below is
    # an internal hand-off to `build_*_response`, which reads `text` and
    # the counters and never `token_ids`, so nothing serializes it. A
    # consumer that starts reading that key has to convert.
    all_token_ids = new_token_ids()
    all_logprobs = [] if sampling_params.logprobs else None
    finish_reason: str | None = None
    seq = None
    kv_transfer_output_meta_info = None
    num_cached_tokens_seen = 0

    def completion_callback(request_output: RequestOutput):
        nonlocal kv_transfer_output_meta_info, num_cached_tokens_seen
        kv_transfer_output_meta_info = getattr(
            request_output, "kv_transfer_params_output", None
        )
        _ct = getattr(request_output, "num_cached_tokens", 0)
        if _ct:
            num_cached_tokens_seen = _ct
        now = time.time()
        call_soon_unless_closed(
            loop,
            token_queue.put_nowait,
            {
                "token_ids": request_output.output_tokens,
                "logprobs": request_output.logprobs,
                "finished": request_output.finished,
                "finish_reason": request_output.finish_reason,
                "ts": now,
            },
        )

    def do_preprocess():
        return engine.io_processor.preprocess(
            prompt_or_tokens,
            sampling_params,
            stream_callback=completion_callback,
            kv_transfer_params=kv_transfer_params,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
            stop_token_sequences=stop_token_sequences,
        )

    early_params = _early_handoff_params(kv_transfer_params)
    if early_params is not None:
        kv_transfer_params = early_params

    seq = await _preprocess_off_loop(do_preprocess)
    try:
        _validate_sequence_context_length(seq, sampling_params)
    except Exception:
        engine.io_processor.requests.pop(seq.id, None)
        raise
    if early_params is None:
        await _submit_engine_requests([seq])
    else:
        transfer_id = early_params["transfer_id"]
        # Before the submit: P may schedule the request at once.
        _early_answers().expect(
            transfer_id,
            lambda: loop.call_soon_threadsafe(
                token_queue.put_nowait, {_EARLY_SCHEDULED: True}
            ),
        )
        try:
            await _submit_engine_requests([seq])
        except BaseException:
            _early_answers().forget(transfer_id)
            raise

    if early_params is not None:
        dp_rank = seq.pd_routed_dp_rank
        if dp_rank is None:
            # Admission happened somewhere that does not report the rank, so
            # no D could find this source. Fail closed instead of stranding P.
            _early_answers().forget(transfer_id)
            with contextlib.suppress(Exception):
                engine.core_mgr.abort_request(seq.id)
            engine.io_processor.requests.pop(seq.id, None)
            raise RuntimeError("P/D early handoff: DP rank unknown at dispatch")
        await _wait_until_scheduled(seq, token_queue, transfer_id)
        response = {
            "text": "",
            "token_ids": new_token_ids(),
            "logprobs": [] if sampling_params.logprobs else None,
            "finish_reason": "length",
            "num_tokens_input": seq.num_prompt_tokens,
            "num_tokens_output": 0,
            "ttft": 0.0,
            "tpot": 0.0,
            "latency": time.time() - timing.started_at,
            "num_cached_tokens": 0,
            "kv_transfer_output_meta_info": _early_handoff_answer(
                early_params["transfer_id"], int(dp_rank)
            ),
            # Read by `_nonstream_response`; no response builder copies it.
            "_early_prefill": _EarlyPrefill(seq, token_queue),
        }
        if return_token_ids:
            response["prompt_token_ids"] = list(seq.prompt_token_ids)
        logger.debug(
            "PD early handoff: request %s transfer %s answered at DP rank %d",
            request_id,
            early_params["transfer_id"],
            dp_rank,
        )
        yield response
        return

    _finished_ok = False
    try:
        while True:
            item = await token_queue.get()
            token_ids = item.get("token_ids") or []
            if timing.add(len(token_ids), item["ts"]):
                record_nonstream_first_token()
            if token_ids:
                all_token_ids.extend(token_ids)
                if all_logprobs is not None:
                    all_logprobs.extend(item.get("logprobs") or [])
            if item.get("finished", False):
                finish_reason = item.get("finish_reason")
                _finished_ok = True
                break
    finally:
        # Two responsibilities, on EVERY exit path:
        #   1) If we didn't finish (client disconnected / cancelled), tell the
        #      engine to stop so the seq doesn't run to max_tokens and burn GPU.
        #   2) Always drop the seq from io_processor.requests. The engine frees
        #      its own KV on finish, but this dict is only cleaned up here for
        #      non-stream requests -- without an unconditional pop, every
        #      completed non-stream request leaks a Sequence (pending grows
        #      forever). Streaming pops via cleanup_stream instead.
        if seq is not None:
            if not _finished_ok:
                with contextlib.suppress(Exception):
                    engine.core_mgr.abort_request(seq.id)
            engine.io_processor.requests.pop(seq.id, None)

    raise_for_server_abort(finish_reason)
    decoded = decode and not sampling_params.logprobs
    text = delivered_text(all_token_ids) if decoded else ""
    num_tokens_input = (
        seq.num_prompt_tokens
        if seq is not None
        else len(
            prompt_or_tokens
            if isinstance(prompt_or_tokens, list)
            else tokenizer.encode(prompt_or_tokens)
        )
    )

    response = {
        "text": text,
        "token_ids": all_token_ids,
        "logprobs": all_logprobs,
        "finish_reason": finish_reason,
        "num_tokens_input": num_tokens_input,
        "num_tokens_output": len(all_token_ids),
        **timing.usage(time.time()),
        "num_cached_tokens": num_cached_tokens_seen,
    }
    if kv_transfer_output_meta_info is not None:
        response["kv_transfer_output_meta_info"] = kv_transfer_output_meta_info
    if return_token_ids and seq is not None:
        # Convert the token array to a JSON-serializable list.
        response["prompt_token_ids"] = list(seq.prompt_token_ids)
    yield response


async def generate_async_multimodal(
    token_ids: list[int],
    multimodal_data: dict[str, Any],
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None = None,
    data_parallel_rank: int | None = None,
    dp_session_id: str | None = None,
    dp_parent_session_id: str | None = None,
    return_token_ids: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """Generate text asynchronously for one multimodal request."""
    token_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    timing = _TokenTiming(time.time())
    all_token_ids = new_token_ids()
    finish_reason: str | None = None
    seq = None
    kv_transfer_output_meta_info = None

    def completion_callback(request_output: RequestOutput):
        nonlocal kv_transfer_output_meta_info
        kv_transfer_output_meta_info = request_output.kv_transfer_params_output
        now = time.time()
        call_soon_unless_closed(
            loop,
            token_queue.put_nowait,
            {
                "token_ids": request_output.output_tokens,
                "finished": request_output.finished,
                "finish_reason": request_output.finish_reason,
                "ts": now,
            },
        )

    def do_preprocess():
        return engine.io_processor.preprocess(
            token_ids,
            sampling_params,
            stream_callback=completion_callback,
            kv_transfer_params=kv_transfer_params,
            multimodal_data=multimodal_data,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
        )

    seq = await _preprocess_off_loop(do_preprocess)
    try:
        _validate_sequence_context_length(seq, sampling_params)
    except Exception:
        engine.io_processor.requests.pop(seq.id, None)
        raise
    await _submit_engine_requests([seq])

    _finished_ok = False
    try:
        while True:
            item = await token_queue.get()
            token_ids_out = item.get("token_ids") or []
            if timing.add(len(token_ids_out), item["ts"]):
                record_nonstream_first_token()
            all_token_ids.extend(token_ids_out)
            if item.get("finished", False):
                finish_reason = item.get("finish_reason")
                _finished_ok = True
                break
    finally:
        # See generate_async: abort on early exit, always pop to avoid leak.
        if seq is not None:
            if not _finished_ok:
                with contextlib.suppress(Exception):
                    engine.core_mgr.abort_request(seq.id)
            engine.io_processor.requests.pop(seq.id, None)

    raise_for_server_abort(finish_reason)
    response = {
        "text": delivered_text(all_token_ids),
        "token_ids": all_token_ids,
        "finish_reason": finish_reason,
        "num_tokens_input": (
            seq.num_prompt_tokens if seq is not None else len(token_ids)
        ),
        "num_tokens_output": len(all_token_ids),
        **timing.usage(time.time()),
    }
    if kv_transfer_output_meta_info is not None:
        # Decode has no media: it seeds its prefix cache and positions with these.
        response["kv_transfer_output_meta_info"] = {
            **kv_transfer_output_meta_info,
            "cache_seed": seq.cache_seed,
            "mrope_position_delta": seq.mrope_position_delta,
        }
    if return_token_ids and seq is not None:
        response["prompt_token_ids"] = list(seq.prompt_token_ids)
    yield response


async def generate_async_fanout(
    prompt_or_tokens: str | list[int],
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None = None,
    multimodal_data: dict[str, Any] | None = None,
    data_parallel_rank: int | None = None,
    dp_session_id: str | None = None,
    dp_parent_session_id: str | None = None,
    return_token_ids: bool = False,
    stop_token_sequences: list[list[int]] | None = None,
    decode: bool = True,
) -> list[dict[str, Any]]:
    """Non-streaming n>1 path: fan out N siblings and await all of them.

    Returns a list of per-sibling output dicts in the same shape as
    :func:`generate_async` yields for n==1, so response builders can treat
    each entry the same way.

    Shared prompt token IDs are returned only in the first output.
    """

    n = int(sampling_params.n)
    assert n >= 1

    shared_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    started_at = time.time()
    per_tokens = [new_token_ids() for _ in range(n)]
    per_logprobs = [[] for _ in range(n)] if sampling_params.logprobs else None
    per_timing = [_TokenTiming(started_at) for _ in range(n)]
    per_finish_reason: list[str | None] = [None] * n
    finished = [False] * n

    def make_callback(idx: int):
        def _cb(request_output: RequestOutput) -> None:
            now = time.time()
            call_soon_unless_closed(
                loop,
                shared_queue.put_nowait,
                (
                    idx,
                    {
                        "token_ids": request_output.output_tokens,
                        "logprobs": request_output.logprobs,
                        "finished": request_output.finished,
                        "finish_reason": request_output.finish_reason,
                        "ts": now,
                    },
                ),
            )

        return _cb

    stream_callbacks = [make_callback(i) for i in range(n)]

    def do_preprocess():
        return engine.io_processor.preprocess_fanout(
            prompt_or_tokens,
            sampling_params,
            stream_callbacks=stream_callbacks,
            kv_transfer_params=kv_transfer_params,
            multimodal_data=multimodal_data,
            parent_request_id=request_id,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
            stop_token_sequences=stop_token_sequences,
        )

    seqs = await _preprocess_off_loop(do_preprocess)
    try:
        for seq in seqs:
            _validate_sequence_context_length(seq, sampling_params)
    except Exception:
        for seq in seqs:
            engine.io_processor.requests.pop(seq.id, None)
        raise
    await _submit_engine_requests(seqs)
    num_tokens_input = seqs[0].num_prompt_tokens

    _all_finished = False
    try:
        while not all(finished):
            idx, item = await shared_queue.get()
            if finished[idx]:
                continue
            tokens = item.get("token_ids") or []
            if per_timing[idx].add(len(tokens), item["ts"]):
                record_nonstream_first_token()
            if tokens:
                per_tokens[idx].extend(tokens)
                if per_logprobs is not None:
                    per_logprobs[idx].extend(item.get("logprobs") or [])
            if item.get("finished", False):
                # One the server ended: the others are not waited for (one
                # the engine had not taken in yet goes on), but aborted below.
                raise_for_server_abort(item.get("finish_reason"))
                per_finish_reason[idx] = item.get("finish_reason")
                finished[idx] = True
        _all_finished = True
    finally:
        # Abort any sibling still running on early exit; always pop all seqs.
        for _seq in seqs:
            if not _all_finished:
                try:
                    engine.core_mgr.abort_request(_seq.id)
                except Exception:
                    logger.debug("abort_request failed on teardown", exc_info=True)
            engine.io_processor.requests.pop(_seq.id, None)

    finished_at = time.time()
    decoded = decode and not sampling_params.logprobs
    outputs: list[dict[str, Any]] = []
    for i in range(n):
        outputs.append(
            {
                "text": delivered_text(per_tokens[i]) if decoded else "",
                "token_ids": per_tokens[i],
                "logprobs": per_logprobs[i] if per_logprobs is not None else None,
                "finish_reason": per_finish_reason[i],
                "num_tokens_input": num_tokens_input,
                "num_tokens_output": len(per_tokens[i]),
                **per_timing[i].usage(finished_at),
            }
        )
    if return_token_ids and seqs:
        outputs[0]["prompt_token_ids"] = list(seqs[0].prompt_token_ids)
    return outputs


def validate_model(requested_model: str | None) -> None:
    """Validate that the requested model matches the server's model."""
    if requested_model is None:
        return

    normalized_requested = requested_model.rstrip("/")
    normalized_served = model_name.rstrip("/")
    if normalized_requested != normalized_served:
        raise HTTPException(
            status_code=400,
            detail=f"Requested model '{requested_model}' does not match "
            f"server model '{model_name}'",
        )


def _validate_return_token_ids(
    return_token_ids: bool | None, stream: bool | None
) -> None:
    """Prompt token IDs can be returned only in non-streaming responses."""
    if not return_token_ids:
        return
    if stream:
        raise ValueError(
            "return_token_ids is not supported with stream=true; the ids are "
            "returned on the response body, which a stream does not have"
        )


def _validate_chunked_receive(params: dict[str, Any] | None) -> None:
    """Reject unroutable D requests before enqueue or successful SSE headers.

    The router cancels the waiting P request on this HTTP error. A worker-only
    receive failure would let D recover locally while P waits for ready forever.
    """
    if not params or not (
        params.get("chunked_transfer") and params.get("do_remote_prefill")
    ):
        return
    cfg = engine.config
    if not chunked_topology_supported(
        params.get("remote_tp_size", 1),
        cfg.tensor_parallel_size,
        cfg.pipeline_parallel_size,
    ):
        raise HTTPException(
            status_code=400,
            detail="Chunked P/D requires D PP=1 and D TP a multiple of positive P TP",
        )
    # D declares this clause in /kv_transfer_info through the same predicate
    # (`chunked_receive_capability`), so a negotiating router never sends it.
    if _per_request_state_under_dcp(cfg):
        raise HTTPException(
            status_code=400,
            detail="Chunked P/D does not send per-request state to a DCP decode",
        )


def _validate_kv_transfer_params(params: dict[str, Any] | None) -> None:
    """Refuse handoff metadata no leg can serve, before enqueue or SSE headers.

    Every endpoint that takes `kv_transfer_params` calls this first.
    """
    if not params:
        return
    _validate_chunked_receive(params)
    check_media_handoff(params, _get_engine_max_model_len())


def resume_engine_params(request, n: int) -> dict[str, Any]:
    """`_resume_engine_params`; a leg that will not pull the KV an evacuated
    decode kept for it (a refused leg, a handoff of other tokens) tells that
    decode at once (`release_declined_pull`), which would otherwise hold it
    until ATOM_PD_EVACUATED_SOURCE_S."""
    try:
        params = _resume_engine_params(request, n)
    except ValueError:
        release_declined_pull(request)
        raise
    if not params.get("do_remote_prefill"):
        release_declined_pull(request)
    return params


# The Mooncake side channel's release message (mooncake_connector.MSG_RELEASE),
# spelled here so the frontend does not import the transfer engine.
_MSG_RELEASE = b"release"


def release_declined_pull(request, send=None) -> None:
    """Release the KV of ``request.atom_resume.handoff`` on the evacuated
    decode that keeps it: a release to each of its ranks, counted as all its
    readers' (`MooncakeConnector._record_release`). Best effort, off the
    caller's thread."""
    handoff = (request.atom_resume or {}).get("handoff")
    if not isinstance(handoff, dict) or not handoff.get("pd_evacuated"):
        return
    import threading

    import msgpack

    try:
        from atom.kv_transfer.disaggregation.port_offset import (
            side_channel_port_offset,
        )

        tp = max(1, int(handoff.get("tp_size") or 1))
        dp_rank = int(handoff.get("remote_dp_rank") or 0)
        dp_size = max(1, int(handoff.get("remote_dp_size") or 1))
        base = int(handoff["remote_handshake_port"])
        host = str(handoff["remote_host"])
        payload = msgpack.dumps(
            {"transfer_id": handoff["transfer_id"], "consumer_tp_size": 1}
        )
        addrs = [
            f"tcp://{host}:{base + side_channel_port_offset(dp_rank, r, tp, 0, 1, dp_size)}"
            for r in range(tp)
        ]
    except (KeyError, TypeError, ValueError):
        logger.warning("evacuated handoff without a source endpoint: not released")
        return
    logger.info(
        "declining the pull of evacuated transfer %s: releasing it on %s",
        handoff.get("transfer_id"),
        addrs,
    )
    if send is None:
        send = _send_releases
    threading.Thread(target=send, args=(addrs, payload), daemon=True).start()


def _send_releases(addrs: list[str], payload: bytes) -> None:
    import zmq

    context = zmq.Context.instance()
    for addr in addrs:
        sock = context.socket(zmq.DEALER)
        try:
            sock.setsockopt(zmq.LINGER, 5000)
            sock.connect(addr)
            sock.send_multipart([_MSG_RELEASE, payload])
        except Exception:
            logger.exception("releasing an evacuated transfer on %s failed", addr)
        finally:
            sock.close()


def _resume_engine_params(request, n: int) -> dict[str, Any]:
    """The engine's ``kv_transfer_params`` for a decode leg a parallel switch
    evacuated from another decode (``request.atom_resume``): no P/D receive,
    P's Store key layout (a store resume of the prompt, or a recompute), and
    the tokens the evacuated decode made, which the frontend makes the
    request's first outputs (`resume_outputs`)."""
    made = (request.atom_resume or {}).get("output_token_ids") or []
    if not isinstance(made, list) or not all(
        isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in made
    ):
        raise ValueError("atom_resume.output_token_ids must list token ids")
    if n != 1:
        raise ValueError("a resumed decode leg has one choice (n=1)")
    if made and not request.stream:
        raise ValueError("only a stream resumes after tokens it already sent")
    if made and request.logprobs:
        raise ValueError("a stream with logprobs cannot resume after its tokens")
    handoff = request.kv_transfer_params or {}
    if leaves_media_on_prefill(handoff):
        raise ValueError(
            "an image decode leg cannot resume: its prefill kept the image"
        )
    params: dict[str, Any] = {PD_RESUME: True, PD_RESUME_OUTPUT_IDS: list(made)}
    text_tokens = (request.atom_resume or {}).get("text_tokens")
    if text_tokens is not None:
        if isinstance(text_tokens, bool) or not isinstance(text_tokens, int):
            raise ValueError("atom_resume.text_tokens must be an integer")
        params[PD_RESUME_TEXT_TOKENS] = text_tokens
    for key in ("store_layout", "store_owners"):
        if key in handoff:
            params[key] = handoff[key]
    pull = _evacuated_pull(request, made)
    if pull is not None:
        # The evacuated decode kept the KV: a P/D receive from it, the last
        # made token its first token; the Store resume above if it fails.
        params.update(pull)
        params["do_remote_prefill"] = True
        params["first_token_id"] = made[-1]
    return params


def _evacuated_pull(request, made: list[int]) -> dict[str, Any] | None:
    """The handoff of the decode that kept this stream's KV
    (``atom_resume.handoff``), if it describes exactly the tokens made."""
    handoff = (request.atom_resume or {}).get("handoff")
    if not isinstance(handoff, dict) or not handoff.get("pd_evacuated"):
        return None
    if not made or handoff.get("num_output_tokens") != len(made):
        logger.warning(
            "evacuated handoff names %s tokens, the stream carried %d: "
            "recomputing instead of pulling",
            handoff.get("num_output_tokens"),
            len(made),
        )
        return None
    if handoff.get("first_token_id") != made[-1]:
        logger.warning("evacuated handoff's last token differs: recomputing")
        return None
    return dict(handoff)


def _engine_kv_transfer_params(
    kv_transfer_params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Copy KV metadata without IDs already passed as the engine prompt."""
    if kv_transfer_params is None or "prompt_token_ids" not in kv_transfer_params:
        return kv_transfer_params
    return {k: v for k, v in kv_transfer_params.items() if k != "prompt_token_ids"}


def _prepare_prompt(
    messages,
    template_kwargs: dict[str, Any],
    *,
    tools,
    preserve_tool_call_arguments: bool,
) -> tuple[PrefixEncoding | list[int], str]:
    """Render and tokenize the engine's way, in one executor step for
    ``/v1/messages`` and ``/v1/responses``.

    Returns ``(engine_input, text)``: what preprocess takes in place of the
    prompt (no second tokenize), and the text the engine runs, which seeds the
    reasoning channel. The prompt is never cut: cutting drops its end, the
    latest turn and the generation prompt. Admission refuses an over-long one
    (``ContextLengthError``)."""
    prompt = apply_chat_template(
        tokenizer,
        custom_message_encoder,
        messages,
        tools=tools,
        preserve_tool_call_arguments=preserve_tool_call_arguments,
        **template_kwargs,
    )
    return engine.io_processor.encode_prompt(prompt), prompt


def _renders_without_mid_system(
    messages, template_kwargs: dict[str, Any], tools
) -> bool:
    """Whether the template takes ``messages`` once the system messages inside
    the conversation (after the first non-system one) are dropped: run only
    after it refused them, to tell a template that wants its system messages
    first from one that failed for another reason."""
    first = next(
        (i for i, m in enumerate(messages) if m.role != "system"), len(messages)
    )
    kept = [m for i, m in enumerate(messages) if i < first or m.role != "system"]
    if len(kept) == len(messages):
        return False
    try:
        apply_chat_template(
            tokenizer,
            custom_message_encoder,
            kept,
            tools=tools,
            preserve_tool_call_arguments=preserve_tool_call_arguments,
            **template_kwargs,
        )
    except Exception:  # noqa: BLE001 - the caller re-raises the original
        return False
    return True


async def _prepare_engine_input(
    messages,
    template_kwargs: dict[str, Any],
    *,
    tools,
    kv_transfer_params: dict[str, Any] | None,
) -> tuple[PrefixEncoding | list[int], dict[str, Any] | None, bool]:
    """``(engine_input, multimodal_data, starts_in_reasoning)`` for
    ``/v1/messages`` and ``/v1/responses``: a request with images prepared as
    on the chat path, one without through ``_prepare_prompt``."""
    if _has_multimodal_content(messages):
        if kv_transfer_params is not None:
            # Only `/v1/chat/completions` hands an image request off (its
            # prefill returns the cache seed and MRoPE delta the decode needs);
            # here neither leg could finish it: refused, not a router error or
            # a stall.
            raise ValueError("image input cannot be combined with kv_transfer_params")
        _get_multimodal_processor()  # on the loop, as the chat path does
        token_ids, multimodal_data = await asyncio.to_thread(
            _prepare_multimodal_inputs, messages, template_kwargs, tools
        )
        starts = prompt_tokens_start_in_reasoning(token_ids, tokenizer.decode)
        return token_ids, multimodal_data, starts
    engine_input, prompt = await asyncio.to_thread(
        _prepare_prompt,
        messages,
        template_kwargs,
        tools=tools,
        preserve_tool_call_arguments=preserve_tool_call_arguments,
    )
    return engine_input, None, prompt_starts_in_reasoning(prompt)


def _generate_nonstream(
    engine_input,
    multimodal_data: dict[str, Any] | None,
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None,
) -> AsyncGenerator[dict[str, Any], None]:
    """The engine call for what ``_prepare_engine_input`` returned."""
    if multimodal_data is None:
        return generate_async(
            engine_input,
            sampling_params,
            request_id,
            kv_transfer_params=kv_transfer_params,
        )
    # No PD handoff: `_prepare_engine_input` refused one with images.
    return generate_async_multimodal(
        engine_input, multimodal_data, sampling_params, request_id
    )


def _with_kv_transfer_params(response: dict, final_output: dict) -> dict:
    """Return the prefill's KV location to the PD router, as chat does."""
    if "kv_transfer_output_meta_info" in final_output:
        response["kv_transfer_params"] = final_output["kv_transfer_output_meta_info"]
    return response


async def setup_streaming_request(
    prompt_or_tokens: str | list[int] | PrefixEncoding,
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None = None,
    multimodal_data: dict[str, Any] | None = None,
    data_parallel_rank: int | None = None,
    dp_session_id: str | None = None,
    dp_parent_session_id: str | None = None,
    stop_token_sequences: list[list[int]] | None = None,
    decode: bool = True,
) -> tuple[int, StreamOutputCollector, int]:
    """Set up a streaming request with the engine.

    Returns ``(seq_id, stream_collector, num_prompt_tokens)``.
    ``num_prompt_tokens`` is the engine-computed prompt length so the stream
    response generator does not have to re-tokenize the prompt on the event
    loop. ``decode=False`` leaves the chunks without text: token ids only.
    """
    stream_collector = StreamOutputCollector(request_id)
    stream_loop = asyncio.get_running_loop()
    _stream_loops[request_id] = stream_loop
    _request_start_times[request_id] = time.time()

    # The detokenizer lives in this closure, so it is freed when the engine
    # drops the callback on the stream's last chunk -- no registry, no cleanup.
    assert _stream_batch_dispatcher is not None
    detokenizer = _stream_batch_dispatcher.new_state(
        decode=decode and not sampling_params.logprobs
    )
    # A stream another decode began: decode its tokens here first, so the
    # deltas continue where it stopped.
    prime_resumed(
        stream_collector,
        detokenizer.detokenizer,
        list((kv_transfer_params or {}).get(PD_RESUME_OUTPUT_IDS) or ()),
        (kv_transfer_params or {}).get(PD_RESUME_TEXT_TOKENS),
    )

    def stream_callback(request_output: RequestOutput) -> None:
        _send_stream_chunk_direct(
            request_output, request_id, stream_collector, stream_loop, detokenizer
        )

    def do_preprocess():
        seq = engine.io_processor.preprocess(
            prompt_or_tokens,
            sampling_params,
            stream_callback=stream_callback,
            kv_transfer_params=kv_transfer_params,
            multimodal_data=multimodal_data,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
            stop_token_sequences=stop_token_sequences,
        )
        _seq_id_to_request_id[seq.id] = request_id
        return seq

    seq = None
    try:
        seq = await _preprocess_off_loop(do_preprocess)
        _validate_sequence_context_length(seq, sampling_params)
        # debug, not info: this runs once per request, on the event loop, and
        # logging takes a lock the engine's output threads are also contending
        # for. A loop-stall watchdog at concurrency 8192 caught 26 stalls over a
        # run and 9 of them were sitting on this line, up to 3.3 s each -- long
        # enough that the server accepts no new request at all and the GPUs run
        # dry waiting for work. Anything per-request logged from here has to
        # stay off info. %-style, not an f-string: the arguments are formatted
        # only if the record is emitted, and this runs once per request with
        # debug off.
        logger.debug("API: Created request_id=%s, seq_id=%s", request_id, seq.id)
        await _submit_engine_requests([seq])
    except BaseException:  # a cancel too: no stream reader will clean up
        cleanup_request(request_id)
        if seq is not None:
            _seq_id_to_request_id.pop(seq.id, None)
            engine.io_processor.requests.pop(seq.id, None)
        raise

    return seq.id, stream_collector, seq.num_prompt_tokens


def cleanup_stream(seq_id: int, aborted: bool = False) -> None:
    """Tear down one stream. A fan-out request runs this once per sibling.

    ``aborted`` says the stream did NOT reach its normal end (client disconnect
    or abnormal generator teardown), so the seq is likely still running in the
    engine and must be stopped. On normal completion pass False (the default):
    the engine has already dropped the seq, so an abort would be a guaranteed
    no-op that just floods the control path (one broadcast per engine core, per
    request).
    """
    _seq_id_to_request_id.pop(seq_id, None)
    if aborted:
        try:
            engine.core_mgr.abort_request(seq_id)
        except Exception:
            logger.debug("abort_request failed on teardown", exc_info=True)
    engine.io_processor.requests.pop(seq_id, None)


def cleanup_request(request_id: str) -> None:
    """Tear down what a request owns beyond its individual streams.

    Runs once, after every one of the request's streams has been cleaned up.
    Separate from :func:`cleanup_stream` because a fan-out has n streams but
    one request: folding both into one call meant these two pops ran n times,
    n-1 of them no-ops, and made a caller pass a seq id and a request id
    together when each half only needs one of them.
    """
    _stream_loops.pop(request_id, None)
    _request_start_times.pop(request_id, None)


class _ClientDisconnected(Exception):
    """Raised when a non-streaming client hangs up mid-generation."""

    def __init__(self, request_id: str):
        super().__init__(request_id)
        self.request_id = request_id


async def _listen_for_disconnect(request) -> None:
    """Block until the client sends an ``http.disconnect`` ASGI event.

    Unlike polling ``request.is_disconnected()`` on a timer, this awaits the
    disconnect event directly, so detection is immediate and costs nothing while
    the client stays connected.
    """
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


async def _race_disconnect(coro, raw_request, request_id):
    """Race an awaitable against client disconnect (vLLM ``with_cancellation``
    style).

    Starlette does NOT cancel a *non-streaming* request handler when the client
    goes away (unlike StreamingResponse, which is cancelled on http.disconnect).
    Without this, an abandoned non-stream request keeps ``await``-ing the engine
    until it hits ``max_tokens`` -- burning GPU on output nobody will read AND
    leaking the seq(s) in ``io_processor.requests`` (their finally never fires).

    We run ``coro`` (which produces the final result) as a task alongside a task
    that awaits the ASGI ``http.disconnect`` event. Whichever finishes first
    wins; the loser is cancelled. On disconnect, the coro's cancellation
    propagates into its ``await`` points so its own ``try/finally`` runs ->
    ``abort_request`` + ``io_processor.requests.pop`` (for fan-out, this aborts
    every sibling). We then raise ``_ClientDisconnected``.

    ``request.receive()`` is safe here because the request body has already
    been read to EOF before this runs, so there is no unread body for
    ``receive()`` to race against: on the plain routes FastAPI parsed it into a
    pydantic model before the handler ran; on ``PD_LATE_KV_PATH``,
    ``_read_late_kv_request`` drains it with ``_LateKvBody.rest()``.
    """
    handler_task = asyncio.ensure_future(coro)

    # No ASGI request object (e.g. internal call) -> just await the coro.
    if raw_request is None:
        return await handler_task

    disconnect_task = asyncio.ensure_future(_listen_for_disconnect(raw_request))

    done, pending = await asyncio.wait(
        [handler_task, disconnect_task],
        return_when=asyncio.FIRST_COMPLETED,
    )

    # Cancel the loser and let its cancellation settle (drives the coro's own
    # finally -> abort_request when the handler is the loser). Only swallow the
    # expected CancelledError; log anything else, and let BaseException
    # (KeyboardInterrupt/SystemExit) propagate.
    for task in pending:
        task.cancel()
    for task in pending:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning(
                f"Error tearing down cancelled task for request {request_id}",
                exc_info=True,
            )

    if handler_task in done:
        return handler_task.result()

    logger.info(f"Client disconnected (non-stream), aborting request {request_id}")
    raise _ClientDisconnected(request_id)


async def _run_nonstream_with_disconnect(agen, raw_request, request_id):
    """Drive a non-stream ``generate_async*`` async-*generator* while watching
    for client disconnect.

    Thin wrapper over :func:`_race_disconnect` that collects the generator's
    last yielded output. Use :func:`_race_disconnect` directly for the fan-out
    path, whose ``generate_async_fanout`` is a coroutine returning a list.
    """

    async def _collect():
        final_output = None
        async for output in agen:
            final_output = output
        return final_output

    return await _race_disconnect(_collect(), raw_request, request_id)


async def setup_streaming_request_fanout(
    prompt_or_tokens: str | list[int],
    sampling_params: SamplingParams,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None = None,
    multimodal_data: dict[str, Any] | None = None,
    data_parallel_rank: int | None = None,
    dp_session_id: str | None = None,
    dp_parent_session_id: str | None = None,
) -> tuple[list[int], StreamOutputCollector, int]:
    """Fan-out variant of :func:`setup_streaming_request`.

    Creates ``sampling_params.n`` sibling sequences sharing one output
    collector. Every callback pushes ``(sibling_index, chunk_data)`` tuples so
    the merge-stream consumer can rewrite ``choices[0].index`` correctly.

    Returns ``(seq_ids, shared_collector, num_prompt_tokens)``. All siblings
    tokenize the same prompt once, so ``num_prompt_tokens`` is shared and lets
    the stream response generator skip re-tokenizing on the event loop.
    """
    n = int(sampling_params.n)
    assert n >= 1

    shared_collector = StreamOutputCollector(request_id)
    stream_loop = asyncio.get_running_loop()
    _stream_loops[request_id] = stream_loop
    _request_start_times[request_id] = time.time()

    assert _stream_batch_dispatcher is not None

    def make_callback(idx: int):
        # One detokenizer per sibling, held by the closure that feeds it.
        detokenizer = _stream_batch_dispatcher.new_state(
            decode=not sampling_params.logprobs
        )

        def _cb(request_output: RequestOutput) -> None:
            _send_stream_chunk_tagged(
                request_output,
                request_id,
                idx,
                shared_collector,
                stream_loop,
                detokenizer,
            )

        return _cb

    stream_callbacks = [make_callback(i) for i in range(n)]

    def do_preprocess():
        seqs = engine.io_processor.preprocess_fanout(
            prompt_or_tokens,
            sampling_params,
            stream_callbacks=stream_callbacks,
            kv_transfer_params=kv_transfer_params,
            multimodal_data=multimodal_data,
            parent_request_id=request_id,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
        )
        for seq in seqs:
            _seq_id_to_request_id[seq.id] = request_id
        return seqs

    seqs = []
    try:
        seqs = await _preprocess_off_loop(do_preprocess)
        for seq in seqs:
            _validate_sequence_context_length(seq, sampling_params)
        # debug for the same reason as its single-sequence counterpart:
        # per-request logging on the event loop stalls it under load.
        logger.debug(
            "API: Created fan-out request_id=%s, n=%s, seq_ids=%s",
            request_id,
            n,
            [seq.id for seq in seqs],
        )
        await _submit_engine_requests(seqs)
    except BaseException:  # a cancel too: no stream reader will clean up
        cleanup_request(request_id)
        for seq in seqs:
            _seq_id_to_request_id.pop(seq.id, None)
            engine.io_processor.requests.pop(seq.id, None)
        raise
    return [seq.id for seq in seqs], shared_collector, seqs[0].num_prompt_tokens


# ============================================================================
# FastAPI Application
# ============================================================================


async def _refresh_metrics_once() -> None:
    """Take one snapshot from the engine and publish it.

    Owns its own accounting: `metrics_refresh_errors` means "the exported
    series are stale", which is this function not completing and nothing else.
    """
    if engine is None:
        return
    try:
        # A local read of the snapshots EngineCore pushes, so it runs inline on
        # the loop -- no executor thread, and no writer on the control socket.
        _metrics_exporter.update(engine.get_metrics_statistics())
    except Exception:
        _metrics_exporter.record_refresh_error()
        logger.warning("Failed to refresh Prometheus metrics", exc_info=True)


async def _reclaim_watch_once() -> None:
    """Check whether this process's collector has started finding cycles."""
    reclaim_watch("api_server")


async def _periodic(interval: float, step: Callable[[], Awaitable[None]]) -> None:
    """Run `step` on a fixed cadence for the life of the process.

    The guard is the point, and there is one copy of it because that is the
    invariant a second copy loses. Nothing awaits these tasks until shutdown,
    so an exception escaping here is silent: asyncio records "never retrieved"
    and the job stops, leaving whatever it maintained frozen at its last value
    and still being served.

    `CancelledError` needs no clause -- it is a BaseException, so shutdown
    stops these regardless.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            await step()
        except Exception:
            logger.warning("%s failed", step.__name__, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    await asyncio.to_thread(initialize_tracing)
    metrics_interval = envs.ATOM_METRICS_UPDATE_INTERVAL_S
    logger.info("Server started successfully and ready to accept requests")
    tune_gc()
    maybe_attach_gc_debug_callback("api_server")
    # A front-end worker holds no engine metrics: the hub answers /metrics.
    refresh_metrics = _frontend_hub_uds is None
    if refresh_metrics:
        await _refresh_metrics_once()
    # The engine was built in `main()`, so this is the last point before the
    # first request at which everything reachable is still startup state.
    freeze_gc_heap("api_server")
    # After the freeze, or the baseline carries startup's own collections.
    arm_reclaim_watch()
    _background_tasks[:] = [
        asyncio.create_task(_periodic(interval, step), name=step.__name__)
        for interval, step in (
            (metrics_interval, _refresh_metrics_once),
            (_GC_WATCH_INTERVAL_SECONDS, _reclaim_watch_once),
            (metrics_interval, _publish_frontend_stats_once),
        )
        if (refresh_metrics or step is not _refresh_metrics_once)
        and (_frontend_stats is not None or step is not _publish_frontend_stats_once)
    ]
    try:
        yield
    finally:
        for task in _background_tasks:
            task.cancel()
        # `gather` rather than suppressing `CancelledError` around each await:
        # that swallows a cancellation aimed at shutdown itself, which makes
        # shutdown the thing that cannot be stopped.
        await asyncio.gather(*_background_tasks, return_exceptions=True)
        _background_tasks.clear()
        await _metrics_exporter.wait_for_render()
        logger.info("Server shutting down, releasing resources...")
        try:
            try:  # gRPC first: its calls end, seqs aborted, while the engine runs
                if _stop_grpc_server is not None:
                    await asyncio.to_thread(_stop_grpc_server)
            finally:
                if engine is not None:
                    engine.close()
                if encoder is not None:
                    encoder.close()
        finally:
            try:
                # After the engine: its output threads flush into the hub.
                if _frontend_hub is not None:
                    _frontend_hub.close()
            finally:
                await asyncio.to_thread(shutdown_tracing)


app = FastAPI(title="ATOM OpenAI API Server", lifespan=lifespan)
app.add_middleware(
    RequestTimingMiddleware,
    observe_ttft=_request_metrics.observe_time_to_first_token,
)
app.add_middleware(TraceMiddleware, model=lambda: model_name)

# Management routes that read the engine. With --api-server-count > 1 the
# process that owns the engine (the hub) answers them, and a front-end worker
# relays them over the hub's Unix socket; every other route is served where it
# arrives. Register such a route with `_engine_route`, not `@app.get`.
_ENGINE_ROUTES: set[str] = set()
_frontend_hub_session = None
# Hop-by-hop or recomputed by the relay.
_RELAY_SKIP_HEADERS = frozenset(("host", "content-length", "transfer-encoding"))


def _engine_route(path: str, **kwargs):
    """``app.api_route`` for a route the engine-owning process answers."""
    _ENGINE_ROUTES.add(path)
    kwargs.setdefault("methods", ["GET"])
    return app.api_route(path, **kwargs)


async def _publish_frontend_stats_once() -> None:
    board, index = _frontend_stats
    board.publish(index, oldest_waiting_since())


# What an encoder-only server answers; every other route needs the engine.
_ENCODER_ONLY_ROUTES = frozenset(
    (
        "/v1/chat/completions",
        "/beta/chat/completions",
        "/v1/models",
        "/health",
        "/metrics",
    )
)


@app.middleware("http")
async def _refuse_engine_routes_without_engine(request: Request, call_next):
    """Under --encoder-only, refuse the routes the absent engine would serve."""
    if encoder is None or request.url.path in _ENCODER_ONLY_ROUTES:
        return await call_next(request)
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": f"an encoder-only server does not serve {request.url.path}",
                "type": "invalid_request_error",
                "code": 400,
            }
        },
    )


@app.middleware("http")
async def _forward_to_frontend_hub(request: Request, call_next):
    """In a front-end worker, relay the engine's management routes (health,
    metrics, profiling, cache and debug stats) to the hub."""
    global _frontend_hub_session
    if _frontend_hub_uds is None or request.url.path not in _ENGINE_ROUTES:
        return await call_next(request)
    import aiohttp

    if _frontend_hub_session is None:
        _frontend_hub_session = aiohttp.ClientSession(
            connector=aiohttp.UnixConnector(path=_frontend_hub_uds),
            timeout=aiohttp.ClientTimeout(total=None),
        )
    try:
        return await _relay_to_hub(request)
    except aiohttp.ClientError:
        # Workers serve before the hub binds its socket and after it exits,
        # and the hub can go away mid-reply.
        return JSONResponse({"detail": "Engine hub is not serving"}, status_code=503)


async def _relay_to_hub(request: Request) -> Response:
    async with _frontend_hub_session.request(
        request.method,
        f"http://hub{request.url.path}",
        params=list(request.query_params.multi_items()),
        data=await request.body(),
        headers={
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _RELAY_SKIP_HEADERS
        },
    ) as reply:
        return Response(
            content=await reply.read(),
            status_code=reply.status,
            headers={
                k: v
                for k, v in reply.headers.items()
                if k.lower() not in _RELAY_SKIP_HEADERS
                and k.lower() != "content-encoding"
            },
        )


# ---- Error handlers ----

# ATOM_PD_LATE_KV's decode leg (see pd_late_kv_chat_completions below).
PD_LATE_KV_PATH = "/v1/pd/late_kv/chat/completions"

# Generation routes whose errors use the OpenAI envelope.
_OPENAI_ERROR_ROUTES = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/beta/chat/completions",
        "/beta/completions",
        # The router relays the late-KV decode leg's errors to the client.
        PD_LATE_KV_PATH,
    }
)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
):
    path = request.url.path
    if path not in _OPENAI_ERROR_ROUTES and path != "/v1/messages":
        return await request_validation_exception_handler(request, exc)
    # Do not serialize exc.body, input values or arbitrary Pydantic ctx objects.
    message = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors()
    )
    error = {"message": message, "type": "invalid_request_error"}
    content = {"error": error}
    if path == "/v1/messages":
        content["type"] = "error"
    else:
        error["code"] = 422
    return JSONResponse(status_code=422, content=content)


@app.exception_handler(HTTPException)
async def openai_http_error_handler(request: Request, exc: HTTPException):
    # HTTPException bypasses the ValueError/Exception handlers. Keep its status
    # and headers, but use the same OpenAI error envelope on generation routes.
    if request.url.path not in _OPENAI_ERROR_ROUTES:
        return await http_exception_handler(request, exc)
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": {
                "message": str(exc.detail),
                "type": (
                    "invalid_request_error"
                    if exc.status_code < 500
                    else "internal_server_error"
                ),
                "code": exc.status_code,
            }
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": str(exc),
                "type": "invalid_request_error",
                # OpenAI's code for it, on which Codex compacts or reports an
                # exhausted context instead of a generic 400.
                "code": (
                    "context_length_exceeded"
                    if isinstance(exc, ContextLengthError)
                    else 400
                ),
            }
        },
    )


@app.exception_handler(Exception)
async def general_error_handler(request: Request, exc: Exception):
    logger.error("Unhandled error: %s", exc, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": str(exc),
                "type": "internal_server_error",
                "code": 500,
            }
        },
    )


# ---- Endpoints ----


def _model_reasoning_rules(default=CHAT_REASONING_RULES):
    return getattr(custom_message_encoder, "reasoning_rules", None) or default


def _effective_thinking_enabled(kwargs):
    # Validate against the same defaults and normalization used by the encoder,
    # on a copy so a predicate cannot change the prompt configuration.
    effective = dict(getattr(custom_message_encoder, "defaults", {}))
    effective.update(kwargs)
    if custom_message_encoder is not None:
        effective = custom_message_encoder.prepare_kwargs(effective)
    if reasoning_toggle is None:
        return True
    name, off_value, on_value = reasoning_toggle
    return effective.get(name, on_value) != off_value


async def _configure_structured_output(
    sampling_params,
    schema,
    channel,
    *,
    tools=None,
    tool_choice=None,
    strict_schemas=None,
    kv_transfer=None,
    multimodal=False,
    custom_stops=False,
):
    if schema is None and not strict_schemas:
        return
    try:
        await configure_request(
            engine,
            tokenizer,
            _get_engine_config(),
            sampling_params,
            schema,
            channel,
            parser_cls=tool_call_parser_cls,
            tools=tools,
            tool_choice=tool_choice,
            kv_transfer=kv_transfer,
            multimodal=multimodal,
            relaxed_mtp=envs.ATOM_ENABLE_RELAXED_MTP,
            synthetic=synthetic_token_text is not None,
            strict_schemas=strict_schemas,
            custom_stops=custom_stops,
        )
    except ValueError as exc:
        if schema is not None:
            raise
        # Only strict tools asked for the grammar, and the refusals are
        # worded for JSON Schema output: name what the client did ask for.
        raise ValueError(f"strict function tools: {exc}") from exc


async def configure_chat_structured_output(
    sampling_params,
    schema,
    channel,
    *,
    tools,
    all_tools,
    tool_choice,
    strict_schemas=None,
    kv_transfer=None,
    multimodal=False,
    custom_stops=False,
):
    """A chat's grammar: its response format or strict tools, else its tool calls
    held to `all_tools`, the top-level tools and those its messages declare.
    `custom_stops`: stops given as ids, which `sampling_params` does not carry."""
    await _configure_structured_output(
        sampling_params,
        schema,
        channel,
        tools=tools,
        tool_choice=tool_choice,
        strict_schemas=strict_schemas,
        kv_transfer=kv_transfer,
        multimodal=multimodal,
        custom_stops=custom_stops,
    )
    if schema is None and not strict_schemas and tool_call_parser_cls is not None:
        await configure_tool_call_grammar(
            engine,
            _get_engine_config(),
            sampling_params,
            channel,
            parser_cls=tool_call_parser_cls,
            tools=all_tools,
            tool_choice=tool_choice,
            kv_transfer=kv_transfer,
            multimodal=multimodal,
            relaxed_mtp=envs.ATOM_ENABLE_RELAXED_MTP,
            synthetic=synthetic_token_text is not None,
            custom_stops=custom_stops,
        )


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, raw_request: Request):
    """Handle chat completion requests (OpenAI-compatible)."""
    return await _chat_completions(request, raw_request)


@app.post("/beta/chat/completions")
async def beta_chat_completions(
    request: BetaChatCompletionRequest, raw_request: Request
):
    """Chat completions plus DeepSeek's beta assistant-prefix completion."""
    return await _chat_completions(request, raw_request)


# ---------------------------------------------------------------------------
# ATOM_PD_LATE_KV: decode leg of the router's concurrent P/D dispatch.
# ---------------------------------------------------------------------------
# PD_LATE_KV_PATH: atomesh (--atom-pd-concurrent) opens this request at the
# same time as the prefill leg and streams a two-line body: line 1 is the chat
# request, line 2 -- sent once P answers -- is `{"kv_transfer_params": {...}}`.
# D parses and validates line 1 while P parses its own copy, so the large-body
# ingest leaves the P->D critical path. Nothing reaches the engine before line
# 2, so a failed prefill (the router aborts the body, or it ends early) never
# enqueues anything on D. With the flag off the route answers 404, which the
# router takes as "fall back to the serial relay".


class _LateKvBody:
    """Newline-framed reader over a streamed request body."""

    def __init__(self, raw_request: Request):
        self._chunks = raw_request.stream().__aiter__()
        self._buf = bytearray()
        self._eof = False

    async def line(self) -> bytes | None:
        """The next line without its newline; None once the body is exhausted."""
        start = 0
        while True:
            pos = self._buf.find(b"\n", start)
            if pos >= 0:
                line = bytes(self._buf[:pos])
                del self._buf[: pos + 1]
                return line
            if self._eof:
                return None
            start = len(self._buf)
            try:
                self._buf += await self._chunks.__anext__()
            except StopAsyncIteration:
                self._eof = True

    async def rest(self) -> bytes:
        while not self._eof:
            try:
                self._buf += await self._chunks.__anext__()
            except StopAsyncIteration:
                self._eof = True
        return bytes(self._buf)


def _parse_late_kv_line(line: bytes) -> dict[str, Any]:
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise HTTPException(400, f"late-kv line is not JSON: {exc}") from exc
    kv = data.get("kv_transfer_params") if isinstance(data, dict) else None
    if not isinstance(kv, dict):
        raise HTTPException(400, "late-kv line must carry a kv_transfer_params object")
    return kv


@app.post(PD_LATE_KV_PATH, include_in_schema=False)
async def pd_late_kv_chat_completions(raw_request: Request):
    """Chat completion whose KV metadata arrives after the request body."""
    if not envs.ATOM_PD_LATE_KV:
        raise HTTPException(404, "ATOM_PD_LATE_KV is off")
    try:
        request = await _read_late_kv_request(raw_request)
    except ClientDisconnect:
        # The router dropped the leg (prefill failed or client left) before
        # line 2: nothing was enqueued, so there is nothing to clean up.
        logger.debug("late-kv decode leg disconnected before kv_transfer_params")
        return Response(status_code=499)
    return await _chat_completions(request, raw_request)


async def _read_late_kv_request(raw_request: Request) -> ChatCompletionRequest:
    body = _LateKvBody(raw_request)
    head = await body.line()
    if head is None:
        raise HTTPException(400, "late-kv body has no request line")
    try:
        payload = json.loads(head)
    except ValueError as exc:
        raise HTTPException(400, f"late-kv request line is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "late-kv request line must be a JSON object")
    try:
        request = ChatCompletionRequest.model_validate(payload)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(), body=payload) from exc
    # Release line 1's raw bytes and parsed dict before waiting on P: for a
    # multi-MB prompt-id body they would otherwise double the pending hold.
    del payload, head
    if request.kv_transfer_params is not None:
        raise HTTPException(
            400, "late-kv request line must not carry kv_transfer_params"
        )
    # Everything above overlapped with P. Now wait for P's answer.
    line = await body.line()
    if line is None:
        raise HTTPException(400, "late-kv body ended before kv_transfer_params")
    kv = _parse_late_kv_line(line)
    if (await body.rest()).strip():
        raise HTTPException(400, "late-kv body has data after kv_transfer_params")
    request.kv_transfer_params = kv
    return request


async def _chat_completions(
    request: ChatCompletionRequest | BetaChatCompletionRequest, raw_request: Request
):
    # The beta contract comes with the beta request model; /v1 ignores a
    # `prefix` flag, as it always has.
    beta = isinstance(request, BetaChatCompletionRequest)
    route = "beta_chat_completions" if beta else "chat_completions"
    validate_model(request.model)
    _validate_kv_transfer_params(request.kv_transfer_params)

    try:
        request.tools = normalize_chat_tools(request.tools)
        validate_chat_request(request)
        # Before any work: an image's source, form and place are the client's
        # to get right, and nothing is fetched until they are.
        messages = check_chat_images(request.get_messages())
        assistant_prefix = None
        if beta:
            messages, assistant_prefix = take_assistant_prefix(
                messages, custom_message_encoder
            )
        logprob_codec = None
        merged_kwargs = dict(default_chat_template_kwargs)
        if request.chat_template_kwargs:
            merged_kwargs.update(request.chat_template_kwargs)
        # Forward K3 template controls the chat template needs but that pydantic
        # does not otherwise thread through: structured-output response_format,
        # a string tool_choice ("auto"/"none"/"required"), and thinking/effort.
        if request.response_format is not None:
            merged_kwargs["response_format"] = request.response_format
        if isinstance(request.tool_choice, str):
            merged_kwargs["tool_choice"] = request.tool_choice
        rules = _model_reasoning_rules()
        merged_kwargs = apply_reasoning_controls(
            merged_kwargs,
            reasoning_toggle,
            resolve_thinking(request, rules=rules),
            rules=rules,
        )
        compatibility = api_compatibility_for(custom_message_encoder)
        required_channel = chat_required_channel(
            request.tool_choice, request_tools(request), merged_kwargs
        )

        _validate_return_token_ids(request.return_token_ids, request.stream)
        sampling_params = request_sampling_params(
            request,
            logprobs=bool(request.logprobs),
            top_logprobs=request.top_logprobs or 0,
            required_channel=required_channel,
        )
        effective_n = sampling_params.n

        if request.logprobs:
            sampling_params.validate_logprob_options(
                _get_engine_config(),
                kv_transfer=request.kv_transfer_params,
                multimodal=_has_multimodal_content(messages),
                synthetic=synthetic_token_text is not None,
            )
            logprob_codec = getattr(app.state, "logprob_codec", None)
            if logprob_codec is None or logprob_codec.tokenizer is not tokenizer:
                logprob_codec = TokenBytes(tokenizer)
                app.state.logprob_codec = logprob_codec

        schema = schema_from_format(request.response_format)
        # Strict function tools are a beta feature; /v1 keeps ignoring `strict`.
        strict_schemas = {}
        if beta and request.tool_choice != "none":
            tools = request.tools or ()
            if any(tool["function"].get("strict") is True for tool in tools):
                # Off the event loop: a new tool's meta-schema check takes
                # milliseconds.
                strict_schemas = await asyncio.to_thread(strict_tool_schemas, tools)
            else:
                # Nothing to check but how `strict` is spelled.
                strict_schemas = strict_tool_schemas(tools)
        if assistant_prefix is not None and (schema is not None or strict_schemas):
            # The grammar constrains the reply from its first token, and a
            # prefix has already written part of it.
            raise ValueError(
                "an assistant prefix cannot be combined with structured output "
                "or strict tools"
            )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        set_request_id(request_id)
        dp_session_id, dp_parent_session_id = _get_dp_session_affinity_ids(raw_request)
        dp_routing = {
            "data_parallel_rank": request.data_parallel_rank,
            "dp_session_id": dp_session_id,
            "dp_parent_session_id": dp_parent_session_id,
        }

        _log_request_model("request", request_id, request)

        multimodal_data = None
        kv_transfer_params = request.kv_transfer_params
        has_media = _has_multimodal_content(messages)
        # A media decode leg's client-body b64 ids are not expanded; it runs on
        # its prefill's ids from kv_transfer_params (`get_prompt_token_ids`).
        media_decode_leg = has_media and bool(
            (kv_transfer_params or {}).get("do_remote_prefill")
        )
        pretokenized = request.get_prompt_token_ids(media_decode_leg=media_decode_leg)
        # A decode leg takes its prefill's expanded ids; its media went to P.
        # Without P's cache seed its blocks would hash as text: keep the media.
        is_multimodal = has_media and not (
            pretokenized is not None and leaves_media_on_prefill(kv_transfer_params)
        )
        if encoder is not None and not is_multimodal:
            raise ValueError("an encoder-only server takes image requests only")
        # ATOM_PROMPT_IDS_B64 on a P/D prefill leg: the caller sent these ids
        # itself, and the PD router forwards that same field to decode.
        # Echoing them as a JSON list would have the router carry a second
        # copy into decode's kv_transfer_params, which decode then has to
        # parse and compare. Any other request (a single server's
        # `return_token_ids`) still echoes, and so does a multimodal prefill:
        # its ids have the image placeholders expanded, which decode needs.
        echo_ids = bool(request.return_token_ids) and not (
            request.prompt_ids_from_b64()
            and not has_media
            and bool((kv_transfer_params or {}).get("do_remote_decode"))
        )
        if assistant_prefix is not None and (is_multimodal or pretokenized is not None):
            # Only rendered text can be continued.
            raise ValueError(
                "an assistant prefix cannot be combined with image input or "
                "prompt_token_ids"
            )
        if is_multimodal:
            # Media loading (blocking network I/O, up to a 30s urlopen) plus
            # processor preprocessing are heavy and would stall the event loop;
            # run them in a worker thread. Warm the processor on the loop first
            # so concurrent cold-start requests don't race on its lazy init.
            _get_multimodal_processor()
            loop = asyncio.get_running_loop()
            prompt_or_tokens, multimodal_data = await loop.run_in_executor(
                None,
                _prepare_multimodal_inputs,
                messages,
                merged_kwargs,
                request.tools,
            )
            if encoder is not None:
                return await _encoder_only_response(
                    request_id, len(prompt_or_tokens), multimodal_data
                )
            if request.ec_transfer_params is not None:
                if accept_ec_transfer_params:
                    # The prefill encode reads these rows instead of running
                    # the tower.
                    multimodal_data["ec_transfer_params"] = request.ec_transfer_params
                else:
                    _warn_ec_transfer_params_dropped()
        elif pretokenized is not None:
            # Reuse prefill IDs to skip template rendering and tokenization.
            prompt_or_tokens = pretokenized
            kv_transfer_params = _engine_kv_transfer_params(kv_transfer_params)
        else:
            prompt_or_tokens = await asyncio.to_thread(
                apply_chat_template,
                tokenizer,
                custom_message_encoder,
                messages,
                tools=request.tools,
                preserve_tool_call_arguments=preserve_tool_call_arguments,
                **merged_kwargs,
            )

        if request.atom_resume is not None:
            # Evacuated from another decode: never a pull from P, which may
            # have freed this KV long ago.
            kv_transfer_params = resume_engine_params(request, effective_n)
        if (
            request.stream
            and envs.ATOM_PD_EVACUATE_PULL
            and kv_transfer_params
            and (
                kv_transfer_params.get("do_remote_prefill")
                or kv_transfer_params.get(PD_RESUME)
            )
        ):
            # A streamed decode leg: an evacuation keeps its KV for the
            # decode that carries the stream on (ATOM_PD_EVACUATE_PULL).
            kv_transfer_params = {**kv_transfer_params, PD_STREAM: True}

        # The K3 template may open the reasoning channel in text or token IDs.
        _reasoning = reasoning_channel(
            (
                prompt_starts_in_reasoning(prompt_or_tokens)
                if isinstance(prompt_or_tokens, str)
                else prompt_tokens_start_in_reasoning(
                    prompt_or_tokens, tokenizer.decode
                )
            ),
            template_kwargs=merged_kwargs,
        )
        if assistant_prefix is not None:
            prompt_or_tokens, _reasoning = continue_prompt(
                prompt_or_tokens, assistant_prefix, _reasoning
            )

        await configure_chat_structured_output(
            sampling_params,
            schema,
            _reasoning,
            tools=request.tools,
            all_tools=request_tools(request),
            tool_choice=request.tool_choice,
            strict_schemas=strict_schemas,
            kv_transfer=request.kv_transfer_params,
            multimodal=_has_multimodal_content(messages),
        )

        _reasoning = structured_response_channel(
            _reasoning, schema, bool(strict_schemas)
        )

        # Streaming
        if request.stream:
            setup = (
                setup_streaming_request_fanout
                if effective_n > 1
                else setup_streaming_request
            )
            sequences, stream_collector, num_prompt_tokens = await setup(
                prompt_or_tokens,
                sampling_params,
                request_id,
                multimodal_data=multimodal_data,
                kv_transfer_params=kv_transfer_params,
                **dp_routing,
            )
            if logprob_codec is not None:
                stream_collector = LogprobCollector(
                    stream_collector,
                    logprob_codec,
                    sampling_params.top_logprobs,
                    effective_n,
                )
            stream_response = (
                stream_chat_response_fanout if effective_n > 1 else stream_chat_response
            )
            gen = stream_response(
                request_id,
                model_name,
                stream_collector,
                sequences,
                num_prompt_tokens,
                cleanup_stream,
                cleanup_request,
                tools=request.tools,
                tool_choice=request.tool_choice,
                reasoning=_reasoning,
                tool_parser_cls=tool_call_parser_cls,
                usage_on_finish=compatibility.usage_on_finish,
                include_usage=bool((request.stream_options or {}).get("include_usage")),
            )
            if sampling_params.json_schema is not None or strict_schemas:
                # Also a tool-call grammar: its decode error ends the stream
                # with an error event, not a truncated success.
                gen = validate_chat_stream(
                    gen, schema, strict_schemas, declared_tool_names(request.tools)
                )
            return StreamingResponse(
                _client_stream(gen, request_id),
                media_type="text/event-stream",
            )

        # Non-streaming
        final_output: dict[str, Any] = {}
        if is_multimodal and effective_n > 1:
            outputs = await _race_disconnect(
                generate_async_fanout(
                    prompt_or_tokens,
                    sampling_params,
                    request_id,
                    multimodal_data=multimodal_data,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=echo_ids,
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )
            if not outputs:
                raise RuntimeError("No output generated")
            resp = build_chat_response_multi(
                request_id,
                model_name,
                outputs,
                tools=request.tools,
                tool_choice=request.tool_choice,
                reasoning=_reasoning,
                tool_parser_cls=tool_call_parser_cls,
                logprob_codec=logprob_codec,
                top_logprobs=sampling_params.top_logprobs,
            )
        elif is_multimodal:
            final_output = await _run_nonstream_with_disconnect(
                generate_async_multimodal(
                    prompt_or_tokens,
                    multimodal_data,
                    sampling_params,
                    request_id,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=echo_ids,
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )
            if final_output is None:
                raise RuntimeError("No output generated")
            resp = build_chat_response(
                request_id,
                model_name,
                final_output["text"],
                final_output,
                tools=request.tools,
                tool_choice=request.tool_choice,
                reasoning=_reasoning,
                tool_parser_cls=tool_call_parser_cls,
                logprob_codec=logprob_codec,
                top_logprobs=sampling_params.top_logprobs,
            )
        elif effective_n > 1:
            outputs = await _race_disconnect(
                generate_async_fanout(
                    prompt_or_tokens,
                    sampling_params,
                    request_id,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=echo_ids,
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )
            if not outputs:
                raise RuntimeError("No output generated")
            resp = build_chat_response_multi(
                request_id,
                model_name,
                outputs,
                tools=request.tools,
                tool_choice=request.tool_choice,
                reasoning=_reasoning,
                tool_parser_cls=tool_call_parser_cls,
                logprob_codec=logprob_codec,
                top_logprobs=sampling_params.top_logprobs,
            )
        else:
            final_output = await _run_nonstream_with_disconnect(
                generate_async(
                    prompt_or_tokens,
                    sampling_params,
                    request_id,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=echo_ids,
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )
            if final_output is None:
                raise RuntimeError("No output generated")
            resp = build_chat_response(
                request_id,
                model_name,
                final_output["text"],
                final_output,
                tools=request.tools,
                tool_choice=request.tool_choice,
                reasoning=_reasoning,
                tool_parser_cls=tool_call_parser_cls,
                logprob_codec=logprob_codec,
                top_logprobs=sampling_params.top_logprobs,
            )
        if schema is not None or strict_schemas:

            for choice in resp.choices:
                validate_output(
                    schema,
                    choice["message"].get("content") or "",
                    choice.get("finish_reason"),
                    tool_calls=bool(choice["message"].get("tool_calls")),
                )
                validate_tool_calls(
                    strict_schemas,
                    choice["message"].get("tool_calls"),
                    choice.get("finish_reason"),
                    declared_tool_names(request.tools),
                )
        _log_request_model("response", request_id, resp)
        # Bypass FastAPI's recursive conversion of the token ID list.
        return _nonstream_response(resp.model_dump(mode="json"), final_output)

    except _ClientDisconnected:
        # Client hung up; seq already aborted + popped. Nothing to return.
        return JSONResponse(status_code=499, content={"detail": "client disconnected"})
    except ContextLengthError as e:
        logger.error(f"Validation error in {route}: {e}")
        # The same 400 body as any other, but with OpenAI's
        # context_length_exceeded code, which Codex reads.
        return await value_error_handler(raw_request, e)
    except ValueError as e:
        logger.error(f"Validation error in {route}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ServerAborted:
        raise  # 503 and why, as it is
    except Exception as e:
        logger.exception("Error in %s", route)
        raise HTTPException(status_code=500, detail=str(e)) from e


def _warn_ec_transfer_params_dropped() -> None:
    global _warned_ec_transfer_params
    if not _warned_ec_transfer_params:
        _warned_ec_transfer_params = True
        logger.warning(
            "Dropping ec_transfer_params: start the server with "
            "--accept-ec-transfer-params to read image embeddings from an "
            "encoder server"
        )


async def _encoder_only_response(
    request_id: str, num_prompt_tokens: int, multimodal_data: dict[str, Any]
) -> JSONResponse:
    """No choices: where the prefill server reads the image embeddings."""
    from atom.ec_transfer import EcStoreFull

    try:
        params = await encoder.encode(multimodal_data)
    except EcStoreFull as e:
        # The router sends the request on without these, and prefill encodes.
        logger.warning("Embedding pool full for %s: %s", request_id, e)
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": str(e),
                    "type": "internal_server_error",
                    "code": 503,
                }
            },
        )
    resp = ChatCompletionResponse(
        id=request_id,
        created=int(time.time()),
        model=model_name,
        choices=[],
        usage={
            "prompt_tokens": num_prompt_tokens,
            "completion_tokens": 0,
            "total_tokens": num_prompt_tokens,
        },
        ec_transfer_params=params,
    )
    return JSONResponse(content=resp.model_dump(mode="json", exclude_none=True))


@app.post("/v1/completions")
async def completions(request: CompletionRequest, raw_request: Request):
    """Handle text completion requests (OpenAI-compatible)."""
    return await _completions(request, raw_request)


@app.post("/beta/completions")
async def beta_completions(request: BetaCompletionRequest, raw_request: Request):
    """Text completions plus DeepSeek's beta fill-in-the-middle (``suffix``)."""
    return await _completions(request, raw_request)


def _check_beta_completion(request: BetaCompletionRequest) -> None:
    """Refuse DeepSeek's completion parameters this server cannot honour."""
    validate_stream_options(request.stream, request.stream_options)
    if request.logprobs is not None:
        raise ValueError(
            "logprobs is not supported on /beta/completions yet; omit it or send null"
        )
    if request.echo and request.suffix is not None:
        raise ValueError("echo cannot be combined with suffix")


def _fill_in_the_middle_prompt(request: BetaCompletionRequest) -> str:
    """Render a ``suffix`` request's prompt in the model's FIM format."""
    if fim_format is None:
        raise ValueError("this model has no fill-in-the-middle format")
    if request.get_prompt_token_ids() is not None or isinstance(request.prompt, list):
        raise ValueError("fill-in-the-middle needs 'prompt' as text, not token IDs")
    if request.prompt is None:
        raise ValueError("fill-in-the-middle needs a 'prompt' as well as the 'suffix'")
    return fim_format.render(request.prompt, request.suffix)


async def _echo_text(request: CompletionRequest) -> str:
    """The prompt as `echo` returns it, ahead of the completion."""
    prompt = request.get_prompt_or_tokens()
    if isinstance(prompt, str):
        return prompt
    # A token prompt can be long: decode it off the event loop.
    return await asyncio.to_thread(tokenizer.decode, prompt)


async def _zero_token_output(
    request: BetaCompletionRequest, prompt_or_tokens: str | list[int]
) -> dict[str, Any]:
    """The output ``max_tokens: 0`` asks for, made without the engine.

    DeepSeek's completions take ``max_tokens >= 0``, and 0 generates nothing:
    the reply is its ``echo`` alone, ended by its length cap. The prompt is
    tokenized as the engine would (``encode_prompt``) for its usage and the
    context check, and the output goes to the builders a generated one does,
    so the response has the same shape. No first token comes, so none is
    timed: an echoed prompt is not one.
    """
    skip_first_token()
    if isinstance(prompt_or_tokens, str):
        encoded = await asyncio.to_thread(
            engine.io_processor.encode_prompt, prompt_or_tokens
        )
        prompt_ids = list(
            encoded.token_ids if isinstance(encoded, PrefixEncoding) else encoded
        )
    else:
        prompt_ids = list(prompt_or_tokens)
    _validate_context_length(len(prompt_ids), 0, _get_engine_max_model_len())
    output: dict[str, Any] = {
        "text": "",
        "finish_reason": "max_tokens",
        "num_tokens_input": len(prompt_ids),
        "num_tokens_output": 0,
    }
    if request.return_token_ids:
        output["prompt_token_ids"] = prompt_ids
    return output


def _nothing_to_clean_up(*_args, **_kwargs) -> None:
    """The cleanup of a stream the engine never ran."""


def _zero_token_stream(
    request_id: str, output: dict[str, Any], n: int, **options
) -> AsyncGenerator[str, None]:
    """``output`` streamed for each of ``n`` choices, as the engine's last
    chunk would be."""
    collector = StreamOutputCollector(request_id)
    ended = {
        "token_ids": [],
        "text": output["text"],
        "finished": True,
        "finish_reason": output["finish_reason"],
    }
    stream_args = (
        output["num_tokens_input"],
        _nothing_to_clean_up,
        _nothing_to_clean_up,
    )
    if n == 1:
        collector.put_nowait(ended)
        return stream_completion_response(
            request_id, model_name, collector, 0, *stream_args, **options
        )
    for index in range(n):
        collector.put_nowait((index, dict(ended)))
    return stream_completion_response_fanout(
        request_id, model_name, collector, list(range(n)), *stream_args, **options
    )


async def _completions(
    request: CompletionRequest | BetaCompletionRequest, raw_request: Request
):
    # DeepSeek's completion parameters come with the beta request model;
    # /v1/completions does not declare them, so it ignores them, as it
    # always has.
    beta = isinstance(request, BetaCompletionRequest)
    route = "beta_completions" if beta else "completions"
    validate_model(request.model)
    _validate_kv_transfer_params(request.kv_transfer_params)

    try:
        _validate_return_token_ids(request.return_token_ids, request.stream)
        if beta:
            _check_beta_completion(request)
        # 0 (only /beta takes it) is answered without the engine, below; the
        # other parameters are checked all the same.
        max_tokens = request.get_max_tokens()
        sampling_params = request_sampling_params(request)
        effective_n = sampling_params.n
        echo, include_usage, usage_on_finish = "", False, False
        if beta:
            include_usage = bool((request.stream_options or {}).get("include_usage"))
            # The deployment's streamed-usage shape, as Chat has it.
            usage_on_finish = api_compatibility_for(
                custom_message_encoder
            ).usage_on_finish
            if request.echo:
                echo = await _echo_text(request)
        # Prefer pre-tokenized IDs; otherwise pass text to preprocessing.
        if beta and request.suffix is not None:
            prompt_or_tokens = _fill_in_the_middle_prompt(request)
        else:
            prompt_or_tokens = request.get_prompt_or_tokens()
        kv_transfer_params = _engine_kv_transfer_params(request.kv_transfer_params)

        request_id = f"cmpl-{uuid.uuid4().hex}"
        set_request_id(request_id)
        dp_session_id, dp_parent_session_id = _get_dp_session_affinity_ids(raw_request)
        dp_routing = {
            "data_parallel_rank": request.data_parallel_rank,
            "dp_session_id": dp_session_id,
            "dp_parent_session_id": dp_parent_session_id,
        }

        _log_request_model("request", request_id, request)

        # Streaming
        if request.stream:
            if max_tokens == 0:
                gen = _zero_token_stream(
                    request_id,
                    await _zero_token_output(request, prompt_or_tokens),
                    effective_n,
                    echo=echo,
                    include_usage=include_usage,
                    usage_on_finish=usage_on_finish,
                )
            elif effective_n > 1:
                seq_ids, stream_collector, num_prompt_tokens = (
                    await setup_streaming_request_fanout(
                        prompt_or_tokens,
                        sampling_params,
                        request_id,
                        kv_transfer_params=kv_transfer_params,
                        **dp_routing,
                    )
                )
                gen = stream_completion_response_fanout(
                    request_id,
                    model_name,
                    stream_collector,
                    seq_ids,
                    num_prompt_tokens,
                    cleanup_stream,
                    cleanup_request,
                    echo=echo,
                    include_usage=include_usage,
                    usage_on_finish=usage_on_finish,
                )
            else:
                seq_id, stream_collector, num_prompt_tokens = (
                    await setup_streaming_request(
                        prompt_or_tokens,
                        sampling_params,
                        request_id,
                        kv_transfer_params=kv_transfer_params,
                        **dp_routing,
                    )
                )
                gen = stream_completion_response(
                    request_id,
                    model_name,
                    stream_collector,
                    seq_id,
                    num_prompt_tokens,
                    cleanup_stream,
                    cleanup_request,
                    echo=echo,
                    include_usage=include_usage,
                    usage_on_finish=usage_on_finish,
                )
            return StreamingResponse(
                _client_stream(gen, request_id),
                media_type="text/event-stream",
            )

        # Non-streaming
        final_output: dict[str, Any] = {}
        if max_tokens == 0:
            output = await _zero_token_output(request, prompt_or_tokens)
            resp = (
                build_completion_response_multi(
                    request_id, model_name, [output] * effective_n, echo=echo
                )
                if effective_n > 1
                else build_completion_response(
                    request_id, model_name, output, echo=echo
                )
            )
        elif effective_n > 1:
            outputs = await _race_disconnect(
                generate_async_fanout(
                    prompt_or_tokens,
                    sampling_params,
                    request_id,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=bool(request.return_token_ids),
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )
            if not outputs:
                raise RuntimeError("No output generated")
            resp = build_completion_response_multi(
                request_id, model_name, outputs, echo=echo
            )
        else:
            final_output = await _run_nonstream_with_disconnect(
                generate_async(
                    prompt_or_tokens,
                    sampling_params,
                    request_id,
                    kv_transfer_params=kv_transfer_params,
                    return_token_ids=bool(request.return_token_ids),
                    **dp_routing,
                ),
                raw_request,
                request_id,
            )

            if final_output is None:
                raise RuntimeError("No output generated")

            resp = build_completion_response(
                request_id, model_name, final_output, echo=echo
            )
        _log_request_model("response", request_id, resp)
        return _nonstream_response(resp.model_dump(mode="json"), final_output)

    except _ClientDisconnected:
        # Client hung up; seq already aborted + popped. Nothing to return.
        return JSONResponse(status_code=499, content={"detail": "client disconnected"})
    except ContextLengthError as e:
        logger.error(f"Validation error in {route}: {e}")
        # The same 400 body as any other, but with OpenAI's
        # context_length_exceeded code, which Codex reads.
        return await value_error_handler(raw_request, e)
    except ValueError as e:
        logger.error(f"Validation error in {route}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ServerAborted:
        raise  # 503 and why, as it is
    except Exception as e:
        logger.exception("Error in %s", route)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/v1/messages")
async def anthropic_messages(request: AnthropicMessagesRequest, raw_request: Request):
    """Handle Anthropic Messages API requests.

    Translates Anthropic format to OpenAI format internally, runs inference,
    and returns Anthropic-formatted responses. Enables Claude Code and other
    Anthropic-compatible tools to use ATOM as a backend.
    """
    _validate_kv_transfer_params(request.kv_transfer_params)
    # One validator over the shape both endpoints share: this path already
    # converts, so validating the conversion leaves a single rule rather than
    # a second one in Anthropic's spelling. It checked nothing before, so a
    # name `/v1/chat/completions` rejects was accepted here. Explicitly 400
    # and before the try, because the handler below turns every exception into
    # a 500 -- wrong for a malformed request, and once the response is
    # streaming it arrives after the client was told the request succeeded.
    try:
        validate_model(request.model)
        validate_tool_list(anthropic_to_openai_tools(request.tools))
        validate_max_tokens(request.max_tokens)
    except (ValueError, HTTPException) as exc:
        message = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
        return JSONResponse(
            status_code=400,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
            },
        )

    try:
        # Convert Anthropic messages to OpenAI format
        openai_messages = anthropic_to_openai_messages(request.messages, request.system)
        if not mid_system_supported:
            openai_messages = fold_mid_system(openai_messages)
        validate_history_tool_calls(openai_messages)

        # Apply chat template
        from .protocol import ChatMessage

        messages = check_chat_images(
            [ChatMessage(**m) for m in openai_messages], tool_results=True
        )

        merged_kwargs = dict(default_chat_template_kwargs)
        # The request's `thinking` was dropped on the floor here, so the model
        # was never told not to think and the endpoint spent three attempts
        # dealing with a chain of thought it had asked for by omission.
        merged_kwargs.update(anthropic_template_kwargs(request, reasoning_toggle))
        drop_reasoning = anthropic_drop_reasoning(request)
        compatibility = api_compatibility_for(custom_message_encoder)
        if compatibility.anthropic_output_effort:
            # Messages thinking is controlled by thinking.type. Its output
            # effort adjusts the budget without implicitly opting into thinking.
            rules = replace(_model_reasoning_rules(), string_effort_enables=False)
            controls = resolve_reasoning_controls(
                thinking=request.thinking,
                effort=(request.output_config or {}).get("effort"),
                rules=rules,
            )
            merged_kwargs = apply_reasoning_controls(
                merged_kwargs, reasoning_toggle, controls, rules=rules
            )
            if controls[0] is False:
                drop_reasoning = True
        # Same answer-it-in-the-prompt rule as `thinking` above, and the chat
        # path already forwards its own spelling of this. `tool_choice` was
        # read off the Anthropic request and then used nowhere at all -- a
        # client that forbade tool calls got `tool_use` blocks and
        # `stop_reason: tool_use`. Translated to the string a chat template
        # expects; the object forms Anthropic has for *requiring* a call have
        # no such spelling, and are not answered here or on the chat path.
        if forbids_tool_calls(request.tool_choice):
            merged_kwargs["tool_choice"] = "none"
        generation_config = engine.config.generation_config
        model_temperature = getattr(generation_config, "temperature", None)
        model_top_p = getattr(generation_config, "top_p", None)
        model_top_k = getattr(generation_config, "top_k", None)
        if model_temperature is None:
            model_temperature = DEFAULT_TEMPERATURE
        if model_top_p is None:
            model_top_p = DEFAULT_TOP_P
        if model_top_k is None:
            model_top_k = DEFAULT_TOP_K

        sampling_params = _build_sampling_params(
            temperature=(
                request.temperature
                if request.temperature is not None
                else model_temperature
            ),
            max_tokens=request.max_tokens,
            max_tokens_is_default="max_tokens" not in request.model_fields_set,
            stop_strings=request.stop_sequences,
            ignore_eos=False,
            top_k=(request.top_k if request.top_k is not None else model_top_k),
            top_p=(request.top_p if request.top_p is not None else model_top_p),
        )

        request_id = uuid.uuid4().hex[:24]
        set_request_id(request_id)
        kv_transfer_params = _engine_kv_transfer_params(request.kv_transfer_params)
        try:
            engine_input, multimodal_data, starts_in_reasoning = (
                await _prepare_engine_input(
                    messages,
                    merged_kwargs,
                    tools=anthropic_to_openai_tools(request.tools),
                    kv_transfer_params=kv_transfer_params,
                )
            )
        except TemplateError as exc:
            # A template that only takes system messages first, which the
            # startup probe let through (mid_system_supported), yet refused on
            # this request's shape. Claude Code answers this 400 by resending
            # with them folded into user turns -- so only when they are what
            # the template refused.
            if await asyncio.to_thread(
                _renders_without_mid_system,
                messages,
                merged_kwargs,
                anthropic_to_openai_tools(request.tools),
            ):
                raise ValueError(
                    f'Unexpected role "system" in messages: this model\'s chat '
                    f"template rejected it ({exc})"
                ) from exc
            raise

        if request.stream:
            # Streaming response
            seq_id, stream_collector, input_tokens = await setup_streaming_request(
                engine_input,
                sampling_params,
                request_id,
                kv_transfer_params=kv_transfer_params,
                multimodal_data=multimodal_data,
            )

            async def generate_anthropic_stream():
                # Unconditional, like the chat path and like both upstreams:
                # whatever reasoning arrives is separated and reported. The
                # request's `thinking` was answered in the prompt, so there is
                # nothing left here for it to decide -- and separating always
                # is what keeps the reasoning out of the tool parser, which is
                # a second reader of this same text.
                #
                # Asked of every dialect, not of one literal: the K3 template
                # opens with `<|open|>think<|sep|>`, which `.endswith("<think>")`
                # does not see, and the assignment it guarded skipped
                # `__post_init__` so the instance was in the thinking state
                # while claiming it did not start there. Which dialect closes
                # it is the model's, resolved at startup -- the filter used to
                # carry none and closed on any registered dialect's marker.
                reasoning_filter = reasoning_channel(
                    starts_in_reasoning,
                    template_kwargs=merged_kwargs,
                ).stream()
                tool_parser = ToolCallStreamParser(
                    parser_cls=tool_call_parser_cls,
                    suppress_calls=forbids_tool_calls(request.tool_choice),
                )
                tool_parser.tools = anthropic_to_openai_tools(request.tools)
                blocks = AnthropicBlocks()
                has_tool_calls = False
                output_tokens = 0
                # Overwritten by a tool call, and otherwise by whatever the
                # engine says. It used to be the constant `end_turn`, so a
                # response cut off at `max_tokens` claimed a normal ending --
                # and a reasoning model asked for no thinking, which produces
                # only reasoning and has all of it dropped, delivered an empty
                # message that also said nothing was wrong. The vocabularies
                # already line up; they were simply never connected.
                # Computed once, at the end, from the two facts that decide
                # it -- exactly as `serving_chat` does. Recomputing it at each
                # send point meant whichever fact arrived last won: a call
                # completing mid-stream froze it at `tool_use`, and the
                # `max_tokens` that arrived three chunks later could never be
                # folded in. Kimi-K2 is the one registered format whose region
                # closes mid-stream, so it is the one that reaches this.
                engine_reason: Any = None

                message_started = False
                # See `_ANTHROPIC_PING_INTERVAL_SECONDS`.
                last_ping = 0.0
                # Assume abort until we reach the normal end of the stream. If
                # the client disconnects, GeneratorExit unwinds through the
                # yields and the finally runs with this still True -> abort.
                aborted = True

                try:
                    while True:
                        chunk_data = await stream_collector.get()
                        if not message_started:
                            cache_read = chunk_data.get("num_cached_tokens", 0)
                            yield stream_message_start(
                                request_id, model_name, input_tokens, cache_read
                            )
                            message_started = True
                        new_text = chunk_data["text"]
                        if chunk_data.get("finish_reason"):
                            engine_reason = chunk_data["finish_reason"]
                        output_tokens += len(chunk_data.get("token_ids", []))
                        finished = chunk_data.get("finished", False)

                        # Phase 1: Reasoning filter. Never None --
                        # `reasoning_channel(...).stream()` always returns a
                        # `ReasoningFilter`. Do not add a skip path back: it
                        # would feed an unseparated chain of thought straight
                        # into the tool parser.
                        segments = reasoning_filter.process(new_text)
                        if finished:
                            segments.extend(
                                reasoning_filter.flush(
                                    stopped=ended_by_stop(engine_reason)
                                )
                            )

                        for field, text in segments:
                            if not text:
                                continue

                            if field == "reasoning_content":
                                if drop_reasoning:
                                    now = time.monotonic()
                                    if now - last_ping >= (
                                        _ANTHROPIC_PING_INTERVAL_SECONDS
                                    ):
                                        last_ping = now
                                        yield _ANTHROPIC_PING_FRAME
                                    continue
                                for _frame in blocks.delta("thinking", text):
                                    yield _frame
                            else:
                                # Phase 2: Tool call detection on content
                                events = tool_parser.process(text)
                                has_tool_calls = has_tool_calls or (
                                    completes_a_tool_call(events)
                                )
                                for _frame in tool_event_frames(events, blocks):
                                    yield _frame

                        if finished:
                            # Flush remaining tool call events
                            events = tool_parser.flush()
                            has_tool_calls = has_tool_calls or (
                                completes_a_tool_call(events)
                            )
                            for _frame in tool_event_frames(events, blocks):
                                yield _frame

                            # A response with no tool call must end on a text
                            # block even when it produced none, because a reply
                            # of pure reasoning still has to carry a `text`
                            # block for clients that read only that.
                            if not has_tool_calls and blocks.kind != "text":
                                for _frame in blocks.open("text"):
                                    yield _frame
                            # Before the last frames, not after. The flag means
                            # "the engine sequence may still be running", and
                            # the engine is done the moment its finished chunk
                            # arrived -- a client hanging up between the two
                            # yields below fired a broadcast abort for a
                            # sequence that had already ended, which is the
                            # control-path flood the flag exists to prevent.
                            # `serving_chat` already sets it here.
                            aborted = False
                            for _frame in blocks.close():
                                yield _frame
                            stop_reason = anthropic_stop_reason_with_calls(
                                engine_reason, has_tool_calls
                            )
                            yield stream_message_delta(stop_reason, output_tokens)
                            yield stream_message_stop()
                            break
                except Exception as exc:
                    # Every block this stream opened has to be closed, and the
                    # client has to be told why. There was no `except` at all:
                    # the endpoint's own handler has already returned by the
                    # time the generator runs, so a raise from the collector,
                    # the reasoning filter or a tool parser cut the response
                    # mid-frame with an open block and no terminator.
                    if isinstance(exc, ServerAborted):
                        aborted = False  # the engine ended it: nothing to abort
                    else:
                        logger.exception("Error streaming anthropic response")
                    for _frame in stream_failure_frames(
                        exc,
                        blocks,
                        output_tokens,
                        opening=(
                            None
                            if message_started
                            else stream_message_start(
                                request_id, model_name, input_tokens, 0
                            )
                        ),
                    ):
                        yield _frame
                finally:
                    cleanup_stream(seq_id, aborted=aborted)
                    cleanup_request(request_id)

            return StreamingResponse(
                _client_stream(generate_anthropic_stream(), request_id),
                media_type="text/event-stream",
                headers={
                    "anthropic-version": "2023-06-01",
                    "x-request-id": request_id,
                },
            )

        # Non-streaming response
        final_output = await _run_nonstream_with_disconnect(
            _generate_nonstream(
                engine_input,
                multimodal_data,
                sampling_params,
                request_id,
                kv_transfer_params,
            ),
            raw_request,
            request_id,
        )
        if final_output is None:
            raise RuntimeError("No output generated")
        input_tokens = final_output["num_tokens_input"]

        raw_text = final_output["text"]
        # Separating is unconditional -- the same call the chat path makes,
        # and what keeps a chain of thought out of the tool parser. Only
        # whether the client is shown it is a question, and the same one the
        # streaming branch above asks.
        # Both stages over the whole output, once, in the order the branch
        # above streams them: reasoning filter, then the tool parser on the
        # content segments it yields. Calling `.split()` here instead
        # flattened the two into `(reasoning, content)` and lost the
        # interleaving at that line.
        events = read_whole_blocks(
            reasoning_channel(
                starts_in_reasoning,
                template_kwargs=merged_kwargs,
            ),
            tool_call_parser_cls,
            raw_text,
            anthropic_to_openai_tools(request.tools),
            suppress_calls=forbids_tool_calls(request.tool_choice),
            stopped=ended_by_stop(final_output.get("finish_reason")),
        )
        if drop_reasoning:
            events = [e for e in events if e[0] != "reasoning"]
        _, tool_calls = flatten_tool_events(events)
        output_tokens = final_output["num_tokens_output"]
        cache_read_input_tokens = final_output.get("num_cached_tokens", 0)
        response = build_anthropic_response(
            request_id=request_id,
            model=model_name,
            events=events,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            # A tool call is its own ending; otherwise whatever the engine
            # said. Omitting this left the parameter's `end_turn` default in
            # place, so the same response cut off at `max_tokens` reported a
            # normal ending with `stream=false` and `max_tokens` with
            # `stream=true`.
            stop_reason=anthropic_stop_reason_with_calls(
                final_output.get("finish_reason"), bool(tool_calls)
            ),
        )
        return _with_kv_transfer_params(response, final_output)

    except _ClientDisconnected:
        # Client hung up; seq already aborted + popped. Nothing to return.
        return JSONResponse(status_code=499, content={"detail": "client disconnected"})
    except ValueError as exc:
        message = (
            anthropic_context_length_message(
                exc.prompt_tokens, exc.max_tokens, exc.limit
            )
            if isinstance(exc, ContextLengthError)
            else str(exc)
        )
        return JSONResponse(
            status_code=400,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
            },
        )
    except Exception as e:
        ended = isinstance(e, ServerAborted)  # by the server: 503, as its stream
        if not ended:
            logger.exception("Error in anthropic_messages")
        return JSONResponse(
            status_code=e.status_code if ended else 500,
            content={
                "type": "error",
                "error": {"type": "api_error", "message": str(e)},
            },
        )


@app.post("/v1/responses")
async def responses_create(raw_request: Request):
    """Handle OpenAI Responses API requests, including Codex tool shapes.

    Codex sends custom tools, namespace groups, and client-side tool search.
    Those are normalized to function tools, run through the same engine path
    as ``/v1/messages``, then restored to the Responses / Codex wire format.
    """
    try:
        body = await raw_request.json()
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Request body must be valid JSON",
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Responses request must be a JSON object",
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )

    # PD handoff metadata rather than a Responses parameter: take it out before
    # the body is checked against the Responses schema.
    kv_transfer_params = body.pop("kv_transfer_params", None)
    if kv_transfer_params is not None and not isinstance(kv_transfer_params, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "kv_transfer_params must be a JSON object",
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )
    _validate_kv_transfer_params(kv_transfer_params)
    kv_transfer_params = _engine_kv_transfer_params(kv_transfer_params)

    compatibility = api_compatibility_for(custom_message_encoder)
    body = compatibility.responses_body(body)
    unsupported = unsupported_responses_parameter(body)
    if unsupported:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": unsupported,
                    "type": "invalid_request_error",
                    "code": "unsupported_parameter",
                }
            },
        )

    try:
        body, codex_context = normalize_codex_request(body)
        request = ResponsesRequest.model_validate(body)
        validate_model(request.model)
        openai_tools = responses_tools_to_openai(request.tools)
        validate_tool_list(openai_tools)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )

    try:
        openai_messages = responses_to_openai_messages(request)
        validate_history_tool_calls(openai_messages)
        from .protocol import ChatMessage

        messages = check_chat_images(
            [ChatMessage(**m) for m in openai_messages], tool_results=True
        )

        merged_kwargs = dict(default_chat_template_kwargs)
        if isinstance(request.tool_choice, str):
            merged_kwargs["tool_choice"] = request.tool_choice
        elif forbids_tool_calls(request.tool_choice):
            merged_kwargs["tool_choice"] = "none"
        rules = _model_reasoning_rules(RESPONSES_REASONING_RULES)
        effort = (
            request.reasoning.get("effort")
            if isinstance(request.reasoning, dict)
            else None
        )
        merged_kwargs = apply_reasoning_controls(
            merged_kwargs,
            reasoning_toggle,
            resolve_reasoning_controls(effort=effort, rules=rules),
            rules=rules,
        )

        generation_config = engine.config.generation_config
        model_temperature = getattr(generation_config, "temperature", None)
        model_top_p = getattr(generation_config, "top_p", None)
        model_top_k = getattr(generation_config, "top_k", None)
        if model_temperature is None:
            model_temperature = DEFAULT_TEMPERATURE
        if model_top_p is None:
            model_top_p = DEFAULT_TOP_P
        if model_top_k is None:
            model_top_k = DEFAULT_TOP_K

        max_tokens = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else DEFAULT_MAX_OUTPUT_TOKENS
        )
        sampling_params = _build_sampling_params(
            temperature=(
                request.temperature
                if request.temperature is not None
                else model_temperature
            ),
            max_tokens=max_tokens,
            max_tokens_is_default=request.max_output_tokens is None,
            stop_strings=request.stop,
            ignore_eos=False,
            top_k=(request.top_k if request.top_k is not None else model_top_k),
            top_p=(request.top_p if request.top_p is not None else model_top_p),
        )

        text_config = getattr(request, "text", None)
        if text_config is not None and not isinstance(text_config, dict):
            raise ValueError("text must be an object")
        schema = schema_from_format((text_config or {}).get("format"), responses=True)
        request_id = f"resp_{uuid.uuid4().hex[:24]}"
        set_request_id(request_id)
        engine_input, multimodal_data, starts_in_reasoning = (
            await _prepare_engine_input(
                messages,
                merged_kwargs,
                tools=openai_tools,
                kv_transfer_params=kv_transfer_params,
            )
        )

        created_at = int(time.time())
        _reasoning = reasoning_channel(
            starts_in_reasoning, template_kwargs=merged_kwargs
        )
        await _configure_structured_output(
            sampling_params,
            schema,
            _reasoning,
            tools=openai_tools,
            tool_choice=request.tool_choice,
            kv_transfer=kv_transfer_params,
            multimodal=multimodal_data is not None,
        )

        _reasoning = structured_response_channel(_reasoning, schema)

        if request.stream:
            seq_id, stream_collector, input_tokens = await setup_streaming_request(
                engine_input,
                sampling_params,
                request_id,
                kv_transfer_params=kv_transfer_params,
                multimodal_data=multimodal_data,
            )

            async def generate_responses_stream():
                reasoning_filter = _reasoning.stream()
                tool_parser = ToolCallStreamParser(
                    parser_cls=tool_call_parser_cls,
                    suppress_calls=forbids_tool_calls(request.tool_choice),
                )
                tool_parser.tools = openai_tools
                emitter = ResponseStreamEmitter(
                    request_id,
                    model_name,
                    context=codex_context,
                    request=request,
                    created_at=created_at,
                )
                has_tool_calls = False
                output_tokens = 0
                opened = False
                aborted = True
                structured_text = []
                try:
                    while True:
                        chunk_data = await stream_collector.get()
                        if not opened:
                            for _frame in emitter.opening_frames():
                                yield _frame
                            opened = True
                        new_text = chunk_data["text"]
                        output_tokens += len(chunk_data.get("token_ids", []))
                        finished = chunk_data.get("finished", False)

                        segments = reasoning_filter.process(new_text)
                        if finished:
                            segments.extend(
                                reasoning_filter.flush(
                                    stopped=ended_by_stop(
                                        chunk_data.get("finish_reason")
                                    )
                                )
                            )

                        for field, text in segments:
                            if not text:
                                continue
                            if field == "reasoning_content":
                                for _frame in emitter.frames_for_events(
                                    [("reasoning", text)]
                                ):
                                    yield _frame
                            else:
                                events = tool_parser.process(text)
                                if schema is not None:
                                    structured_text.extend(
                                        value
                                        for kind, value in events
                                        if kind == "content"
                                    )
                                has_tool_calls = has_tool_calls or (
                                    completes_a_tool_call(events)
                                )
                                for _frame in emitter.frames_for_events(events):
                                    yield _frame

                        if finished:
                            events = tool_parser.flush()
                            if schema is not None:
                                structured_text.extend(
                                    value for kind, value in events if kind == "content"
                                )
                            has_tool_calls = has_tool_calls or (
                                completes_a_tool_call(events)
                            )
                            for _frame in emitter.frames_for_events(events):
                                yield _frame
                            validate_output(
                                schema,
                                "".join(structured_text),
                                chunk_data.get("finish_reason"),
                                tool_calls=has_tool_calls,
                            )
                            aborted = False
                            cache_read = chunk_data.get("num_cached_tokens", 0)
                            usage = {
                                "input_tokens": input_tokens,
                                "output_tokens": output_tokens,
                                "total_tokens": input_tokens + output_tokens,
                                "input_tokens_details": {"cached_tokens": cache_read},
                            }
                            for _frame in emitter.finish_frames(
                                usage=usage,
                                has_tool_calls=has_tool_calls,
                                finish_reason=chunk_data.get("finish_reason"),
                            ):
                                yield _frame
                            break
                except Exception as exc:
                    if isinstance(exc, ServerAborted):
                        aborted = False  # the engine ended it: nothing to abort
                    else:
                        logger.exception("Error streaming responses")
                    for _frame in responses_stream_failure_frames(
                        exc, emitter, opened=opened
                    ):
                        yield _frame
                finally:
                    cleanup_stream(seq_id, aborted=aborted)
                    cleanup_request(request_id)

            return StreamingResponse(
                _client_stream(generate_responses_stream(), request_id),
                media_type="text/event-stream",
                headers={"x-request-id": request_id},
            )

        final_output = await _run_nonstream_with_disconnect(
            _generate_nonstream(
                engine_input,
                multimodal_data,
                sampling_params,
                request_id,
                kv_transfer_params,
            ),
            raw_request,
            request_id,
        )
        if final_output is None:
            raise RuntimeError("No output generated")
        input_tokens = final_output["num_tokens_input"]

        raw_text = final_output["text"]
        events = read_whole_blocks(
            _reasoning,
            tool_call_parser_cls,
            raw_text,
            openai_tools,
            suppress_calls=forbids_tool_calls(request.tool_choice),
            stopped=ended_by_stop(final_output.get("finish_reason")),
        )
        output_tokens = final_output["num_tokens_output"]
        cache_read_input_tokens = final_output.get("num_cached_tokens", 0)
        response = build_responses_response(
            request_id=request_id,
            model=model_name,
            events=events,
            context=codex_context,
            request=request,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            created_at=created_at,
            finish_reason=final_output.get("finish_reason"),
        )
        if schema is not None:

            validate_responses_output(
                schema, response, final_output.get("finish_reason")
            )
        return _with_kv_transfer_params(response, final_output)

    except _ClientDisconnected:
        return JSONResponse(status_code=499, content={"detail": "client disconnected"})
    except ValueError as exc:
        return await value_error_handler(raw_request, exc)
    except ServerAborted as exc:
        return await openai_http_error_handler(raw_request, exc)
    except Exception as e:
        logger.exception("Error in responses_create")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": str(e),
                    "type": "internal_server_error",
                    "code": 500,
                }
            },
        )


@app.get("/v1/models")
async def list_models():
    """List available models."""
    from .model_capabilities import deployment_metadata

    return ModelList(
        data=[
            ModelCard(
                id=model_name,
                **deployment_metadata(_get_engine_config(), custom_message_encoder),
            )
        ]
    ).model_dump(exclude_none=True)


# A parallel switch pair's server that is not the one serving (the guest until
# its first start) answers /health 503 with this, so a router sends it nothing,
# and refuses requests sent to it anyway. Whether a server serves is a file in
# the pair's directory, so every front-end process of it reads the same.
PARALLEL_SWITCH_STOPPED = "parallel switch: stopped"
# The latest prompt of each recent conversation (`parallel_switch.prefetch`);
# made on the first /parallel_switch call, kept from then on.
_recent_prompts = None
_warm_ups: set = set()


def _parallel_switch_serving(role: str) -> bool:
    from atom.parallel_switch.runtime import read_text, serving_file

    d = engine.config.parallel_switch_dir
    return read_text(d, serving_file(role), "1" if role == "owner" else "0") == "1"


def _parallel_switch_stopped() -> bool:
    config = getattr(engine, "config", None)
    if not getattr(config, "parallel_switch_dir", ""):
        return False
    return not _parallel_switch_serving(config.parallel_switch_role)


@app.middleware("http")
async def _refuse_requests_while_switched_away(request: Request, call_next):
    """A parallel switch pair's server not serving runs no request: its weights
    may be in the other server's layout. /v1/models only describes the
    server, so a router can register it while it is stopped."""
    if (
        request.url.path.startswith("/v1/")
        and request.url.path != "/v1/models"
        and _parallel_switch_stopped()
    ):
        return JSONResponse(
            status_code=503,
            content={"error": {"message": PARALLEL_SWITCH_STOPPED, "code": 503}},
        )
    return await call_next(request)


def health_problem() -> str | None:
    """/health's 503 detail, or None while it answers 200; HealthCheck reads it too."""
    if encoder is not None:
        return None
    if engine is None or not engine.core_mgr.is_healthy():
        return "Engine workers unavailable"
    if _parallel_switch_stopped():
        return PARALLEL_SWITCH_STOPPED
    if (lost := weight_session.lost()) is not None:
        return lost
    dead = _frontend_hub.dead_workers() if _frontend_hub is not None else []
    if dead:
        return f"Front-end workers {dead} exited"
    return None


@_engine_route("/health")
async def health():
    """Report readiness of all engine workers, not just the HTTP process."""
    if (problem := health_problem()) is not None:
        raise HTTPException(status_code=503, detail=problem)
    return {"status": "ok"}


@_engine_route("/metrics", methods=["GET", "HEAD"], include_in_schema=False)
async def metrics():
    """Expose cached standalone-engine metrics in Prometheus text format."""
    return Response(
        content=await _metrics_exporter.render_async(),
        headers={"Content-Type": _metrics_exporter.content_type},
    )


@_engine_route("/debug/mtp_stats")
async def get_mtp_stats():
    """Return current speculative decoding acceptance statistics."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine is not initialized")
    try:
        return engine.get_mtp_statistics()
    except Exception as e:
        logger.exception("Failed to get MTP statistics")
        raise HTTPException(
            status_code=500, detail=f"Failed to get MTP statistics: {e!s}"
        )


@_engine_route("/debug/cache_stats")
async def get_cache_stats():
    """Return cumulative prefix-cache reuse statistics."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine is not initialized")
    try:
        return engine.get_cache_statistics()
    except Exception as e:
        logger.exception("Failed to get cache statistics")
        raise HTTPException(
            status_code=500, detail=f"Failed to get cache statistics: {e}"
        ) from e


_STATE_CHECKSUM_TAG = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _reply_rank_name(value) -> str | None:
    """The runner's rank_name (``dp1_tp3`` under DP) from its summary."""
    return value.get("rank_name") if isinstance(value, dict) else None


@_engine_route("/debug/state_checksum", methods=["POST"])
async def post_state_checksum(tag: str = "manual", timeout: float = 300.0):
    """Checksum every rank's model and drafter state into ATOM_DIAG_DIR.

    Off (404) unless ATOM_DIAG_DIR is set. Each runner writes
    ``checksum_<tag>_<rank_name>.tsv`` between steps and answers its summary;
    a deployment collective_rpc cannot reach every runner of (pipeline
    stages, a P/D pair) answers 501 with the reason.
    """
    if not envs.ATOM_DIAG_DIR:
        raise HTTPException(status_code=404, detail="ATOM_DIAG_DIR is not set")
    if not _STATE_CHECKSUM_TAG.fullmatch(tag):
        raise HTTPException(
            status_code=422, detail="tag must match [A-Za-z0-9_-]{1,64}"
        )
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine is not initialized")
    try:
        results = await asyncio.to_thread(
            engine.core_mgr.collective_rpc,
            "state_checksum",
            kwargs={"tag": tag},
            timeout=timeout,
        )
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    return [
        {
            "rank_name": _reply_rank_name(r.value),
            "tp_rank": r.tp_rank,
            "ok": r.ok,
            "value": r.value,
            "error": r.error,
        }
        for r in results
    ]


@app.get("/debug/gc_census")
async def get_gc_census(top: int = 30, types_per_owner: int = 2):
    """Break the collector's scan set down by type, for this process.

    Frontend-local on purpose: the engine and the workers each have their own
    interpreter and their own answer, and it is this process whose scan set
    grows with in-flight streams.

    In a thread because the walk is seconds long at a serving heap and this
    loop is the one delivering every open SSE stream -- inline, one GET would
    stall token delivery for all of them, on a server whose product is
    inter-token latency. The GIL still makes it a pause; it becomes one the
    loop can interleave around rather than a single blocking call.
    """
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _gc_census_executor, gc_census, top, types_per_owner
        )
    except Exception as e:
        logger.exception("Failed to take a GC census")
        raise HTTPException(
            status_code=500, detail=f"Failed to take a GC census: {e}"
        ) from e


def _resolve_kv_transfer_role(kv_cfg: dict) -> tuple[str | None, int]:
    kv_role = kv_cfg.get("kv_role")
    handshake_port = kv_cfg.get("handshake_port", DEFAULT_HANDSHAKE_PORT)
    if kv_role is not None or kv_cfg.get("kv_connector") != "multi":
        return kv_role, handshake_port

    # MultiConnector wraps the real transfer connector. Surface the producer
    # role so a P/D proxy can recognize multi[mooncake-producer + offload] as a
    # prefill node.
    fallback_role = None
    fallback_port = handshake_port
    for sub_cfg in kv_cfg.get("connectors", []):
        sub_role = sub_cfg.get("kv_role")
        if sub_role is None:
            continue
        if fallback_role is None:
            fallback_role = sub_role
            fallback_port = sub_cfg.get("handshake_port", handshake_port)
        if sub_role == "kv_producer":
            return sub_role, sub_cfg.get("handshake_port", handshake_port)
    return fallback_role, fallback_port


@_engine_route("/kv_transfer_info")
async def kv_transfer_info():
    return kv_transfer_info_body()


def kv_transfer_info_body() -> dict:
    """/kv_transfer_info's body, which gRPC's GetServerInfo carries as well."""
    cfg = engine.config
    kv_cfg = cfg.kv_transfer_config or {}
    kv_role, handshake_port = _resolve_kv_transfer_role(kv_cfg)
    info = {
        "tp_size": cfg.tensor_parallel_size,
        "dp_size": cfg.parallel_config.data_parallel_size,
        "kv_role": kv_role,
        "handshake_port": handshake_port,
    }
    producer = _mooncake_connector(cfg, "kv_producer")
    if producer is not None and producer.get("enable_chunked_transfer", False):
        # Router-chunked mode: the router dispatches P and D concurrently.
        info["chunked_transfer"] = _mooncake_producer_endpoint(cfg, producer)
    elif _early_handoff_endpoint() is not None:
        # Router-chunked mode takes precedence; otherwise the router may ask
        # this P for early handoff per request, for a D that can receive it.
        info["early_handoff"] = {"version": EARLY_HANDOFF_VERSION}
    if kv_role == "kv_consumer":
        info["chunked_receive"] = chunked_receive_capability(cfg)
    return info


@_engine_route("/kv_event_sources")
async def kv_event_sources():
    """Where each DP rank of this server publishes KV events, for the Atomesh
    router to subscribe to the ranks it registers."""
    return engine.core_mgr.kv_event_sources


@_engine_route("/server_info")
async def server_info():
    """Server metadata for the Atomesh router.

    The router's dp-aware discovery reads ``dp_size`` here to expand the
    per-DP-rank worker set and enable cache-aware routing to the rank that
    holds a request's prefix.
    """
    return server_info_body()


def server_info_body() -> dict:
    """/server_info's body, which gRPC's GetServerInfo also carries."""
    cfg = engine.config
    return {
        "model_id": model_name,
        "served_model_name": model_name,
        "tp_size": cfg.tensor_parallel_size,
        "dp_size": cfg.parallel_config.data_parallel_size,
    }


def _model_weight_reply(why: list[str], done: str, said: dict):
    """``said``: what the daemon answered (`session.change_weights`). 400:
    refused, the weights are as they were. 409: another stop, load or restore
    is under way. 503: the daemon could not be asked. 500: not done after it began,
    and its ``stopped`` / ``server_not_resumed`` say which servers serve
    nothing until a load (a daemon that went meanwhile aside: `_change`)."""
    if not why:
        return {"success": True, "message": done}
    reply = {"success": False, "message": "\n".join(why)}
    if "stopped" in said:
        reply.update(weight_session.server_state(said))
    status = 400
    for code, kind in ((500, "failed"), (409, "busy"), (503, "unreachable")):
        if said.get(kind):
            status = code
            break
    return JSONResponse(reply, status_code=status)


@_engine_route("/model_weight/load", methods=["POST"])
async def model_weight_load(raw_request: Request):
    """Write the checkpoint at ``model_path`` (another one of this model) into
    the weights this server has from its weight cache daemon, for every server
    that has them. Answers once they serve it."""
    try:
        body = await raw_request.json()
    except ValueError:
        body = None
    model = body.get("model_path") if isinstance(body, dict) else None
    if not isinstance(model, str) or not model:
        return _model_weight_reply(['body must be {"model_path": checkpoint}'], "", {})
    said: dict = {}
    why = await asyncio.to_thread(weight_session.change_weights, "load", model, said)
    return _model_weight_reply(why, f"The weights are now {model}'s.", said)


@_engine_route("/model_weight/stop", methods=["POST"])
async def model_weight_stop():
    """The servers that have this server's weight cache daemon's weights run
    nothing on them until a load or a restore."""
    said: dict = {}
    why = await asyncio.to_thread(weight_session.change_weights, "stop", None, said)
    done = "The weights are stopped until a load or a restore."
    return _model_weight_reply(why, done, said)


@_engine_route("/model_weight/restore", methods=["POST"])
async def model_weight_restore():
    """The weights this server has from its weight cache daemon as their load
    left them: the servers undo what they did to them, and what then still
    differs is written again from the checkpoint. Says what was done."""
    said: dict = {}
    why = await asyncio.to_thread(weight_session.change_weights, "restore", None, said)
    done = "The weights are as their load left them."
    reply = _model_weight_reply(why, done, said)
    if why:
        return reply
    did = ("undone", "storages_differed", "bytes_rewritten")
    return {**reply, **{k: said.get(k) for k in did}}


@_engine_route("/model_weight/status")
async def model_weight_status():
    """The checkpoint this server's weight cache daemon holds."""
    status = await asyncio.to_thread(weight_session.weights_status)
    if status is None:
        detail = "No weight cache daemon holds this server's weights."
        raise HTTPException(status_code=404, detail=detail)
    if "error" in status:  # its daemon has gone
        return JSONResponse(status, status_code=503)
    return status


def _parallel_switch_warm_up(body: dict) -> int:
    """After a start: one-token requests for the conversations to warm up
    (``body["prompts"]``: token id lists from the router, else this server's
    ``body["warm"]`` most recent ones), a few at a time in the background.
    Their KV loads as any request's does; the server serves meanwhile."""
    from atom.parallel_switch.prefetch import warm_up

    prompts = body.get("prompts") or _recent_prompts.latest(int(body.get("warm") or 0))
    if not prompts:
        return 0
    tag = uuid.uuid4().hex[:8]

    async def run_one(tokens: list[int], i: int) -> None:
        params = SamplingParams(max_tokens=1, temperature=0.0)
        async for _ in generate_async(tokens, params, f"ps-warm-{tag}-{i}"):
            pass

    task = asyncio.create_task(
        warm_up(prompts, run_one, int(body.get("warm_concurrency") or 4))
    )
    _warm_ups.add(task)
    task.add_done_callback(_warm_ups.discard)
    return len(prompts)


def _pd_producer_endpoint() -> dict | None:
    """This P/D producer's address as its handoffs name it to a decode
    (`producer_endpoint`): the host and the base handshake port."""
    from atom.utils.network import get_ip

    cfg = getattr(engine.config, "kv_transfer_config", None) or {}
    subs = cfg.get("connectors") if cfg.get("kv_connector") == "multi" else [cfg]
    for sub in subs or []:
        if (
            sub.get("kv_connector") == "mooncake"
            and sub.get("kv_role") == "kv_producer"
        ):
            return {"host": get_ip(), "handshake_port": int(sub["handshake_port"])}
    return None


async def _parallel_switch_retire(d: str, role: str) -> dict:
    """Retire this P/D producer (a pair's guest), the first step of a switch
    to decode: no request comes any more (/health and /v1 answer 503); after
    its step, each prefill not done ends with a 503 the router resends to
    another P (`EngineCore.pd_retire`), its computed chunks saved to the
    Store; a finished prefill no decode has asked for yet is given up, which
    the router tells the decodes (``source_retired``) so they load it from the
    Store. The answer's ``source`` is this producer as those decodes know it.
    The "stop" that follows waits for what is in flight."""
    from atom.model_engine.engine_utility import PD_RETIRE_CMD
    from atom.model_engine.request import SERVER_ABORT_REASON
    from atom.parallel_switch.runtime import RETIRE_FILE, serving_file, write_text

    write_text(d, serving_file(role), "0")
    await asyncio.to_thread(write_text, d, RETIRE_FILE, "1")
    t0 = time.perf_counter()
    try:
        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync,
            PD_RETIRE_CMD,
            900.0,
            reason=SERVER_ABORT_REASON + PARALLEL_SWITCH_STOPPED,
        )
    except Exception as e:
        logger.exception("parallel switch retire failed")
        raise HTTPException(status_code=500, detail=f"retire failed: {e!s}") from e
    return {
        "action": "retire",
        "seconds": time.perf_counter() - t0,
        "results": [r.get("result") for r in replies],
        "source": _pd_producer_endpoint(),
    }


async def _parallel_switch_evacuate(d: str, role: str) -> dict:
    """Take this P/D decode (a pair's owner) away, the first step of a switch
    to prefill: no request comes any more, and after its step every request it
    has ends; a stream with an ``atom_evacuated`` frame carrying the tokens it
    made, which the router resumes on another decode, any other with a 503 the
    router resends (`EngineCore.pd_evacuate`). The "stop" that follows waits
    for what is in flight."""
    from atom.entrypoints.openai.protocol import PARALLEL_SWITCH_EVACUATED
    from atom.model_engine.engine_utility import PD_EVACUATE_CMD
    from atom.model_engine.request import SERVER_ABORT_REASON
    from atom.parallel_switch.runtime import serving_file, write_text

    write_text(d, serving_file(role), "0")
    t0 = time.perf_counter()
    try:
        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync,
            PD_EVACUATE_CMD,
            900.0,
            reason=SERVER_ABORT_REASON + PARALLEL_SWITCH_EVACUATED,
        )
    except Exception as e:
        logger.exception("parallel switch evacuate failed")
        raise HTTPException(status_code=500, detail=f"evacuate failed: {e!s}") from e
    return {
        "action": "evacuate",
        "seconds": time.perf_counter() - t0,
        "results": [r.get("result") for r in replies],
    }


async def _parallel_switch_source_retired(body: dict) -> dict:
    """On a decode: the P/D producer ``body["source"]`` retires. What waits
    for its KV and has not asked for it yet loads it from the Store at its
    next step; what is pulling it goes on."""
    from atom.model_engine.engine_utility import PD_SOURCE_RETIRED_CMD

    source = body.get("source") if isinstance(body, dict) else None
    if not isinstance(source, dict):
        raise HTTPException(status_code=400, detail='body needs {"source": {...}}')
    t0 = time.perf_counter()
    try:
        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync,
            PD_SOURCE_RETIRED_CMD,
            60.0,
            **source,
        )
    except Exception as e:
        logger.exception("parallel switch source_retired failed")
        raise HTTPException(
            status_code=500, detail=f"source_retired failed: {e!s}"
        ) from e
    return {
        "action": "source_retired",
        "seconds": time.perf_counter() - t0,
        "results": [r.get("result") for r in replies],
    }


async def _parallel_switch_kv_peers(body: dict) -> dict:
    """``{"action": "kv_endpoint"}``: where this server's KV connector is
    reached (``endpoint``); ``{"action": "connect_peers", "peers": [...]}``:
    warm the transfer paths to those endpoints in the background (a decode
    then pulls an evacuated decode's KV without a first-contact handshake)."""
    from atom.model_engine.engine_utility import (
        KV_CONNECT_PEERS_CMD,
        KV_ENDPOINT_CMD,
    )

    action = body["action"]
    t0 = time.perf_counter()
    if action == "kv_endpoint":
        cmd, kwargs = KV_ENDPOINT_CMD, {}
    else:
        peers = body.get("peers")
        if not isinstance(peers, list):
            raise HTTPException(status_code=400, detail='body needs {"peers": [...]}')
        cmd, kwargs = KV_CONNECT_PEERS_CMD, {"peers": peers}
    try:
        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync, cmd, 60.0, **kwargs
        )
    except Exception as e:
        logger.exception(f"parallel switch {action} failed")
        raise HTTPException(status_code=500, detail=f"{action} failed: {e!s}") from e
    results = [r.get("result") for r in replies]
    answer = {
        "action": action,
        "seconds": time.perf_counter() - t0,
        "results": results,
    }
    if action == "kv_endpoint":
        # one per DP engine: a peer warms the path to each
        answer["endpoints"] = [r for r in results if isinstance(r, dict)]
    return answer


@_engine_route("/parallel_switch", methods=["POST"])
async def parallel_switch(raw_request: Request):
    """One step of a switch between the two servers that share this server's
    GPUs and weight arenas (``--parallel-switch-dir``): ``{"action": "drain"}``
    (answer /health 503 so a router sends nothing new), ``{"action": "stop"}``
    (serve nothing; what runs waits), ``{"action": "start"}`` (serve again),
    or, on the owner, ``{"action": "move", "to": "guest" | "owner"}`` (move
    the weights to that server's layout; both servers stopped). A switch to
    the guest: stop the owner, move to guest, start the guest; back: stop
    the guest, move to owner, start the owner."""
    from atom.model_engine.engine_utility import (
        PARALLEL_SWITCH_CMD,
        PAUSE_GENERATION_CMD,
        RESUME_GENERATION_CMD,
        WEIGHTS_IN_USE_CMD,
        WEIGHTS_STOPPED_CMD,
    )
    from atom.parallel_switch.runtime import (
        LAYOUT_FILE,
        read_text,
        serving_file,
        write_text,
    )

    config = engine.config
    try:
        body = await raw_request.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("action") == "source_retired":
        # any P/D decode, in a pair or not
        return await _parallel_switch_source_retired(body)
    if isinstance(body, dict) and body.get("action") in (
        "kv_endpoint",
        "connect_peers",
    ):
        # any P/D server, in a pair or not
        return await _parallel_switch_kv_peers(body)
    if not getattr(config, "parallel_switch_dir", ""):
        raise HTTPException(status_code=404, detail="no --parallel-switch-dir")
    d, role = config.parallel_switch_dir, config.parallel_switch_role
    other = "guest" if role == "owner" else "owner"
    global _recent_prompts
    if _recent_prompts is None:
        from atom.parallel_switch.prefetch import RecentPrompts

        _recent_prompts = RecentPrompts()
    action = body.get("action") if isinstance(body, dict) else None
    if action == "drain":
        # /health answers 503 from now on, so a router stops sending; what
        # was sent still runs (the "stop" that follows holds it)
        write_text(d, serving_file(role), "0")
        return {"action": action, "seconds": 0.0, "results": []}
    if action == "retire":
        return await _parallel_switch_retire(d, role)
    if action == "evacuate":
        return await _parallel_switch_evacuate(d, role)
    if action == "evacuated_status":
        # how many evacuated requests' KV still waits for its pull
        from atom.model_engine.engine_utility import PD_EVACUATED_PINNED_CMD

        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync,
            PD_EVACUATED_PINNED_CMD,
            60.0,
        )
        results = [r.get("result") for r in replies]
        pinned = sum(int((r or {}).get("pinned", 0)) for r in results)
        return {"action": action, "pinned": pinned, "results": results}
    if action == "start" and (now := read_text(d, LAYOUT_FILE, "owner")) != role:
        raise HTTPException(
            status_code=409, detail=f"the weights are in the {now} layout, not {role}'s"
        )
    if action == "move" and _parallel_switch_serving(other):
        raise HTTPException(
            status_code=409, detail=f"stop the {other} first: it is serving"
        )
    # A PP head drains its pipeline on a pause (`_pp_head_first`); without PP
    # weights_stopped also waits for what the runners already launched.
    pp = engine.config.pipeline_parallel_size > 1
    if action == "stop":
        cmd, kwargs = (PAUSE_GENERATION_CMD if pp else WEIGHTS_STOPPED_CMD), {}
    elif action == "start":
        cmd, kwargs = (RESUME_GENERATION_CMD if pp else WEIGHTS_IN_USE_CMD), {}
    elif action == "clear":
        # a shared KV pool: what this server cached is gone once the other
        # writes the pool (drops its prefix index). With nothing to recompute
        # it does not wait for its KV transfers in flight: it publishes the
        # pool bytes they still use, and locks the blocks over what the other
        # server's still use (`atom/parallel_switch/kv_handover.py`)
        cmd, kwargs = "clear_kv_cache", {}
    elif action == "move":
        cmd = PARALLEL_SWITCH_CMD
        kwargs = {"to": body.get("to"), "check": bool(body.get("check"))}
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                'body must be {"action": "drain" | "stop" | "clear" | "start" | '
                '"move"}'
            ),
        )
    t0 = time.perf_counter()
    try:
        replies = await asyncio.to_thread(
            engine.core_mgr.broadcast_utility_command_sync, cmd, 900.0, **kwargs
        )
    except Exception as e:
        logger.exception(f"parallel switch {action} failed")
        raise HTTPException(status_code=500, detail=f"{action} failed: {e!s}") from e
    if action == "stop":
        write_text(d, serving_file(role), "0")
    elif action == "start":
        write_text(d, serving_file(role), "1")
        if role == "guest":
            from atom.parallel_switch.runtime import retire_path

            with contextlib.suppress(FileNotFoundError):
                os.remove(retire_path(d))
        warm = _parallel_switch_warm_up(body)
        if warm:
            replies.append({"result": {"warming": warm}})
    answer = {
        "action": action,
        "seconds": time.perf_counter() - t0,
        "results": [r.get("result") for r in replies],
    }
    if action == "move":
        # one answer per DP engine, each its GPU's part: the slowest's time
        answer["moved_seconds"] = max(
            (
                float(r.get("seconds", 0.0))
                for r in answer["results"]
                if isinstance(r, dict)
            ),
            default=0.0,
        )
    if action == "clear":
        # a shared pool's handover (`kv_handover`): bytes this server's
        # transfers still use, blocks of it locked for the other's
        keys = ("published_bytes", "locked_blocks", "locked_pct", "locked_slots")
        answer["handover"] = [
            {k: r[k] for k in keys if k in r} for r in replies if isinstance(r, dict)
        ]
    return answer


@_engine_route("/start_profile", methods=["POST"])
async def start_profile():
    """Start profiling the engine."""
    try:
        engine.start_profile()
        return {"status": "success", "message": "Profiling started"}
    except Exception as e:
        logger.exception("Failed to start profiling")
        raise HTTPException(status_code=500, detail=f"Failed to start profiling: {e!s}")


@_engine_route("/stop_profile", methods=["POST"])
async def stop_profile():
    """Stop profiling the engine."""
    try:
        traces = engine.stop_profile()
        return {
            "status": "success",
            "message": "Profiling stopped. Trace files generated.",
            "traces": traces,
        }
    except Exception as e:
        logger.exception("Failed to stop profiling")
        raise HTTPException(status_code=500, detail=f"Failed to stop profiling: {e!s}")


_offload_lookups_lock = asyncio.Lock()


@_engine_route("/offload/lookups", methods=["POST"])
async def set_offload_lookups(raw_request: Request):
    """Turn the offload tier's lookups for new requests on or off: {"enabled": bool}."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine is not initialized")
    try:
        body = await raw_request.json()
    except ValueError:
        body = None
    enabled = body.get("enabled") if isinstance(body, dict) else None
    if not isinstance(enabled, bool):
        raise HTTPException(
            status_code=400, detail='body must be {"enabled": true|false}'
        )
    try:
        # One call at a time: overlapping broadcasts could reach the ranks in
        # different orders. Off the event loop: each answers between its steps.
        async with _offload_lookups_lock:
            ranks = await asyncio.to_thread(engine.set_offload_lookups, enabled)
    except Exception as e:
        logger.exception("Failed to set offload lookups")
        raise HTTPException(
            status_code=500, detail=f"Failed to set offload lookups: {e!s}"
        )
    if not all(r.get("applied") and r.get("enabled") is enabled for r in ranks):
        # No offload tier that takes it, or one that saves (see the scheduler).
        raise HTTPException(
            status_code=409, detail={"enabled": enabled, "ranks": ranks}
        )
    return {"status": "success", "enabled": enabled, "ranks": ranks}


# ============================================================================
# Main Entry Point
# ============================================================================


def main():
    """Main entry point for the server."""
    global engine, encoder, _stop_grpc_server

    parser = FlexibleArgumentParser(description="ATOM OpenAI API Server")
    EngineArgs.add_cli_args(parser)
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Server host")
    parser.add_argument(
        "--tool-call-parser",
        type=str,
        default="auto",
        help=TOOL_CALL_PARSER_HELP,
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=DEFAULT_PORT,
        help="Server port (note: --port is used for internal engine communication)",
    )
    parser.add_argument(
        "--timeout-keep-alive",
        type=int,
        default=5,
        help=(
            "Seconds the server holds an idle keep-alive connection. Pooling "
            "clients hold their end far longer (aiohttp 15s), so a caller that "
            "pauses longer than this reuses a socket the server already closed "
            "and has to re-send. Raise it past the caller's idle time to stop "
            "that; requests here run for minutes, so uvicorn's 5s is short."
        ),
    )
    parser.add_argument(
        "--disable-uvicorn-access-log",
        action="store_true",
        help=(
            "Stop uvicorn logging a line per HTTP request. It copies a "
            "LogRecord and writes to the same stdout the engine logs to, on "
            "the event loop, and says less than the engine's own "
            "'Request N arrived' line."
        ),
    )
    parser.add_argument(
        "--chat-template",
        type=str,
        default=None,
        help=(
            "Override the tokenizer's chat template. "
            "Accepts a file path to a Jinja template or an inline Jinja string. "
            "Useful for base models that have no built-in chat_template."
        ),
    )
    parser.add_argument(
        "--default-chat-template-kwargs",
        type=str,
        default=None,
        help=(
            "Default kwargs for chat template rendering (JSON string). "
            "Merged with per-request chat_template_kwargs (request wins). "
            "Example: '{\"enable_thinking\": false}'"
        ),
    )
    parser.add_argument(
        "--api-server-count",
        type=int,
        default=1,
        help=(
            "Front-end processes serving the HTTP port. Each one reads, parses, "
            "templates, tokenizes and streams its own requests; the process "
            "that owns the engine keeps routing and answers management "
            "endpoints. Raise it when one process's event loop cannot keep up "
            "with the request rate (long agentic conversations at high "
            "concurrency). 1 serves everything in one process."
        ),
    )
    parser.add_argument(
        "--grpc-port",
        type=int,
        default=None,
        help=(
            "Also serve ATOM's gRPC service, atom.grpc.v1.AtomEngine (token ids "
            "in, token ids out), on this port, from the process that owns the "
            "engine. Needs --api-server-count 1."
        ),
    )
    parser.add_argument(
        "--accept-ec-transfer-params",
        action="store_true",
        help=(
            "Read a chat request's image embeddings from the encoder server its "
            "ec_transfer_params name (E/P/D prefill). Set it only where clients "
            "cannot reach this server except through a router that runs the "
            "encoder and replaces any client-sent ec_transfer_params (ATOMesh); "
            "without it they are dropped and this server encodes images itself."
        ),
    )
    parser.add_argument(
        "--request-log",
        type=str,
        default=None,
        help="Path to JSONL file for logging all API requests and responses (debug)",
    )
    args = parser.parse_args()
    if args.api_server_count < 1:
        parser.error("--api-server-count must be at least 1")
    if args.grpc_port is not None and args.api_server_count > 1:
        parser.error("--grpc-port needs --api-server-count 1")
    if envs.ATOM_PRELOAD == "daemon":
        # A weight cache daemon serves weights, not requests.
        from atom.model_loader.weight_cache.daemon import run_daemon

        run_daemon(EngineArgs.from_cli_args(args))
        return

    _setup_frontend(args)
    if args.grpc_port is not None:
        from atom.entrypoints.grpc.server import startup_refusal

        if (refusal := startup_refusal(tokenizer)) is not None:
            parser.error(refusal)

    engine_args = EngineArgs.from_cli_args(args)
    if engine_args.parallel_switch_dir:
        from atom.parallel_switch.runtime import retire_path
        from atom.process_env import setup_parallel_switch_server

        setup_parallel_switch_server(retire_path(engine_args.parallel_switch_dir))
    if engine_args.encoder_only:
        if args.api_server_count > 1:
            parser.error("--encoder-only serves from one process")
        if args.grpc_port is not None:
            parser.error("--encoder-only serves no gRPC (--grpc-port)")
        logger.info(f"Initializing the vision encoder of {args.model}...")
        _setup_reasoning_and_tools(args)
        encoder = engine_args.create_encoder()
        _serve(args)
        return
    logger.info(f"Initializing engine with model {args.model}...")
    # Remote DP nodes block inside engine startup and never run the API loop.
    # Expose their local mmap metrics on the same configured HTTP port.
    dp_rank = (
        envs.ATOM_DP_RANK
        if envs.is_set("ATOM_DP_RANK")
        else engine_args.data_parallel_rank
    )
    if dp_rank > 0:
        from atom.metrics.prometheus import start_metrics_server

        server, _ = start_metrics_server(args.host, args.server_port)
        try:
            engine_args.create_engine(tokenizer=tokenizer)
        finally:
            server.shutdown()
            server.server_close()
        return
    _setup_reasoning_and_tools(args)

    engine = engine_args.create_engine(tokenizer=tokenizer)
    _setup_stream_dispatch(args)

    # Wire the batched stream-flush hook: per-seq stream callbacks only buffer
    # their chunks into a thread-local; the engine core manager's output thread
    # calls this flush after each step's callbacks to drain the buffer into the
    # per-request stream collectors (one call_soon_threadsafe per event loop).
    # Registered lazily here to avoid the api_server <-> engine_core_mgr import
    # cycle; the core manager leaves the hook as None until this resolves it.
    engine.core_mgr._flush_stream_batch_fn = flush_stream_batch
    if args.api_server_count > 1:
        _start_frontend_workers(args)
    if args.grpc_port is not None:
        from atom.entrypoints.grpc.server import start_grpc_server

        try:  # the module main() runs in: `__main__` under `python -m` on this file
            _stop_grpc_server = start_grpc_server(sys.modules[__name__], args)
        except Exception:
            engine.close()  # its processes would keep the failed launch alive
            raise
    _serve(args)


def _setup_frontend(args) -> None:
    """Request log, tokenizer, chat template and model name: everything a
    front end needs before the engine exists (shared with front-end workers)."""
    global tokenizer, model_name, default_chat_template_kwargs, _request_logger
    global custom_message_encoder, fim_format, accept_ec_transfer_params
    accept_ec_transfer_params = getattr(args, "accept_ec_transfer_params", False)
    if args.request_log:
        _request_logger = logging.getLogger("atom.request_log")
        _request_logger.setLevel(logging.INFO)
        _request_logger.propagate = False
        fh = logging.FileHandler(args.request_log, mode="a")
        fh.setFormatter(logging.Formatter("%(message)s"))
        _request_logger.addHandler(fh)
        logger.info(f"Request logging enabled: {args.request_log}")

    if args.default_chat_template_kwargs:
        default_chat_template_kwargs = json.loads(args.default_chat_template_kwargs)
        logger.info(f"Default chat template kwargs: {default_chat_template_kwargs}")

    logger.info(f"Loading tokenizer from {args.model}...")
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    fim_format = resolve_fim_format(tokenizer)
    if args.chat_template:
        if os.path.isfile(args.chat_template):
            with open(args.chat_template, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()
            logger.info(f"Loaded chat template from file: {args.chat_template}")
        else:
            tokenizer.chat_template = args.chat_template
            logger.info("Using inline chat template from --chat-template argument")

    model_name = args.served_model_name if args.served_model_name else args.model
    custom_message_encoder = load_custom_message_encoder(args.model)


def _setup_reasoning_and_tools(args) -> None:
    """Reasoning dialect, reasoning switch and tool-call parser, read from the
    chat template (shared with front-end workers)."""
    global tool_call_parser_cls, required_tool_channel
    global preserve_tool_call_arguments
    global model_starts_in_reasoning, reasoning_toggle, reasoning_dialect
    global mid_system_supported
    _template_source = chat_template_source(tokenizer, custom_message_encoder)
    _plain_probe = render_probe_prompt(tokenizer, custom_message_encoder, tools=False)
    reasoning_dialect, _dialect_stated = resolve_dialect(
        _template_source, _plain_probe or ""
    )
    logger.info(
        "Reasoning channel: %s%s",
        reasoning_dialect.think_end_marker,
        "" if _dialect_stated else " (no dialect named in the chat template)",
    )
    model_starts_in_reasoning = template_opens_reasoning_implicitly(_template_source)
    if model_starts_in_reasoning:
        logger.info(
            "Chat template closes a reasoning block it never opens; treating "
            "output as reasoning until the end marker."
        )

    reasoning_toggle = resolve_reasoning_toggle(tokenizer, custom_message_encoder)
    if reasoning_toggle is not None:
        _name, _off, _on = reasoning_toggle
        logger.info(f"Reasoning switches on {_name}: {_on!r} on, {_off!r} off.")
    else:
        logger.info(
            "This chat template has no switch for reasoning, so a request "
            "asking for none cannot stop the model producing it. Any that "
            "arrives is still separated and reported, never discarded."
        )

    mid_system_supported = template_takes_mid_system(tokenizer, custom_message_encoder)
    if not mid_system_supported and _plain_probe:
        logger.info(
            "The chat template cannot take a system message inside the "
            "conversation; /v1/messages moves those into user turns."
        )

    tools_probe = render_probe_prompt(tokenizer, custom_message_encoder, tools=True)
    tool_call_parser_cls = resolve_tool_call_parser(
        args.tool_call_parser,
        tokenizer,
        custom_message_encoder,
        model=args.model,
        rendered_probe=tools_probe,
    )
    keeps = template_keeps_tool_call_arguments(tools_probe)
    needs_strings = not keeps and template_needs_tool_call_argument_strings(
        tokenizer, custom_message_encoder
    )
    if needs_strings:
        logger.info(
            "The chat template renders history tool-call arguments as strings; "
            "passing them as sent."
        )
    preserve_tool_call_arguments = keeps or needs_strings
    required_tool_channel = required_call_channel(tool_call_parser_cls, tokenizer)


def _setup_stream_dispatch(args) -> None:
    """The batched stream dispatcher and detokenizer reuse (shared with
    front-end workers)."""
    global synthetic_token_text, _stream_batch_dispatcher
    # Forced acceptance emits draft tokens that nothing verified, and once the
    # context is long enough those degenerate into the dialect's own channel
    # framing and nothing else -- read as structure, correctly, that leaves a
    # response with no content at all. The mode already announces that its text is
    # meaningless, so stand in for it rather than parse it.
    synthetic_token_text = (
        SYNTHETIC_TOKEN_TEXT
        if (
            args.spec_decode_acceptance_length is not None
            or args.spec_decode_acceptance_rate is not None
        )
        else None
    )
    if synthetic_token_text is not None:
        logger.warning(
            "Forced speculative acceptance is on, so every generated token is "
            "delivered as %r instead of its decoded text. Token counts, timings "
            "and throughput are unaffected; the text was already meaningless. "
            "Unset --spec-decode-acceptance-length / --spec-decode-acceptance-rate "
            "to read the model's own output again.",
            SYNTHETIC_TOKEN_TEXT,
        )
    _stream_batch_dispatcher = StreamBatchDispatcher(
        tokenizer,
        synthetic_text=synthetic_token_text,
        observe_inter_token_latency=_stream_metrics.observe_inter_token_latency,
    )
    # Here and not in the dispatcher's constructor: it replays a few thousand
    # updates, which every test that builds a dispatcher would then pay for.
    enable_delta_reuse(
        tokenizer,
        envs.ATOM_DETOKENIZER_DELTA_REUSE,
        envs.ATOM_DETOKENIZER_AUDIT_EVERY,
    )


def _find_jemalloc() -> str | None:
    """jemalloc's soname if the dynamic linker can find it, else None.

    LD_PRELOAD takes a soname and resolves it like any other library, so no
    distro-specific paths are needed.
    """
    import ctypes.util

    return ctypes.util.find_library("jemalloc")


def _loaded_allocator(maps_path="/proc/self/maps") -> str:
    """The malloc this process actually runs on: ld.so only warns when an
    LD_PRELOAD entry fails to load and goes on with glibc malloc."""
    try:
        with open(maps_path) as maps:
            for line in maps:
                if "jemalloc" in line:
                    return line.split()[-1]
    except OSError:
        pass
    return "glibc malloc"


@contextlib.contextmanager
def _frontend_allocator_env():
    """Run the front-end workers on jemalloc.

    Each front-end worker tokenizes and renders very long prompts on many
    threads (default executor + the tokenizers' rayon pool). With glibc malloc
    every thread gets its own arena and the freed memory stays there, so a
    worker's RSS keeps growing for hours. jemalloc returns freed pages to the
    OS and keeps the thread count (and so the tokenizer parallelism) unchanged.

    LD_PRELOAD is only set while the workers are spawned; this process and the
    engine processes (started before) keep their allocator. Without jemalloc on
    the host the workers fall back to glibc malloc with one warning.
    """
    old = os.environ.get("LD_PRELOAD")
    if old is not None and "jemalloc" in old:
        yield old
        return
    lib = _find_jemalloc()
    if lib is None:
        logger.warning(
            "libjemalloc.so.2 not found; front-end workers use glibc malloc "
            "(their memory grows on long runs; install libjemalloc2 to avoid it)"
        )
        yield None
        return
    with scoped_env(LD_PRELOAD=f"{lib}:{old}" if old else lib):
        yield lib


def _start_frontend_workers(args) -> None:
    """--api-server-count > 1: start the hub and spawn the front-end workers,
    which take over the public port. This process then serves management
    endpoints only, on the hub's Unix socket."""
    global _frontend_hub
    import multiprocessing

    from .frontend_workers import FrontendHub

    hub = FrontendHub(
        engine.core_mgr,
        args.api_server_count,
        prepare_structured=engine.prepare_structured_request,
    )
    hub.start()
    _frontend_hub = hub
    _metrics_exporter.attach_frontend_board(hub.stats)
    engine.core_mgr._flush_stream_batch_fn = chain_flush(
        engine.core_mgr._flush_stream_batch_fn, hub.flush
    )
    ctx = multiprocessing.get_context("spawn")
    processes = []
    with _frontend_allocator_env() as allocator:
        for index in range(args.api_server_count):
            proc = ctx.Process(
                target=_frontend_worker_main,
                args=(args, engine.config, hub.connection_info(index), os.getpid()),
                name=f"ATOM-APIServer-{index}",
                daemon=True,
            )
            proc.start()
            processes.append(proc)
    logger.info(
        "Front-end workers %s spawned with LD_PRELOAD allocator %s",
        [proc.pid for proc in processes],
        allocator or "none",
    )
    try:
        hub.wait_for_workers(processes)
    except RuntimeError:
        for proc in processes:
            proc.terminate()
        engine.close()
        raise
    logger.info(
        "Started %d front-end workers on %s:%s; engine hub admin socket %s",
        args.api_server_count,
        args.host,
        args.server_port,
        hub.admin_uds,
    )


def chain_flush(first, then):
    """The engine output thread's per-step flush run as `first`, then `then`:
    with a hub, this process's own streams, then each worker's batch. `then`
    runs even if `first` fails, or the streams it serves would stall."""

    def flush():
        try:
            if first is not None:
                first()
        finally:
            then()

    return flush


def _frontend_worker_main(args, config, info, parent_pid) -> None:
    """Entry point of one front-end worker process."""
    global engine, _frontend_hub_uds, _frontend_stats
    from .frontend_workers import (
        FrontendEngine,
        bind_shared_listener,
        watch_parent,
    )

    watch_parent(parent_pid)
    _frontend_hub_uds = info["admin_uds"]
    _frontend_stats = (info["stats"], info["index"])
    _setup_frontend(args)
    _setup_reasoning_and_tools(args)
    engine = FrontendEngine(config, tokenizer, info)
    _setup_stream_dispatch(args)
    engine.core_mgr._flush_stream_batch_fn = flush_stream_batch
    listener = bind_shared_listener(args.host, args.server_port)
    engine.core_mgr.announce_ready()
    uv_config = uvicorn.Config(
        app,
        loop=_loop_impl(),
        access_log=not args.disable_uvicorn_access_log,
        timeout_keep_alive=args.timeout_keep_alive,
    )
    logger.info(
        "Front-end worker %d serving %s:%s on %s",
        info["index"],
        args.host,
        args.server_port,
        _loaded_allocator(),
    )
    uvicorn.Server(uv_config).run(sockets=[listener])


def _loop_impl() -> str:
    # uvloop replaces the stdlib asyncio selector loop with a libuv-backed one,
    # which is markedly faster at the SSE socket I/O (sock.send / selector
    # register-unregister) that saturates the event loop under high streaming
    # concurrency. Fall back to the default loop if uvloop is unavailable.
    try:
        import uvloop  # noqa: F401

        return "uvloop"
    except ImportError:
        logger.warning(
            "uvloop not installed; falling back to the default asyncio loop."
        )
        return "auto"


def _serve(args) -> None:
    import signal

    def _sigint_handler(signum, frame):
        logger.info("Received SIGINT, shutting down engine...")
        (encoder or engine).close()
        import psutil

        try:
            current = psutil.Process()
            children = current.children(recursive=True)
            psutil.wait_procs(children, timeout=2)
            alive = [c for c in children if c.is_running()]
            for c in alive:
                c.kill()
        except psutil.NoSuchProcess:
            pass
        logger.info("Engine shutdown complete.")
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _sigint_handler)

    loop_impl = _loop_impl()
    if _frontend_hub is not None:
        # The workers own the public port; this process answers the
        # management endpoints they relay.
        logger.info(f"Engine hub serving on {_frontend_hub.admin_uds}")
        uvicorn.run(
            app,
            uds=_frontend_hub.admin_uds,
            loop=loop_impl,
            access_log=not args.disable_uvicorn_access_log,
            timeout_keep_alive=args.timeout_keep_alive,
        )
        return
    logger.info(
        f"Starting server on {args.host}:{args.server_port} (loop={loop_impl})..."
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.server_port,
        loop=loop_impl,
        access_log=not args.disable_uvicorn_access_log,
        timeout_keep_alive=args.timeout_keep_alive,
    )


if __name__ == "__main__":
    main()
