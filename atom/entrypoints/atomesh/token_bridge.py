# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM standalone's Rust frontend, down to LLMEngine.

The Rust server (``atom/mesh/src/routers/atom_bridge``) serves HTTP, renders
the chat template, tokenizes, detokenizes and writes the SSE. What it needs
from Python is this, and only this:

* ``submit_batch`` takes prompts' token ids through
  ``io_processor.preprocess_fanout`` (stop strings, prefix hash chain,
  structured admission -- whatever the engine does with a prompt) and
  ``CoreManager.add_request`` (DP routing, P/D, back-pressure).
* ``abort`` stops what a request left running.
* A P/D leg's ``kv_transfer_params`` go to the engine with its prompt, and a
  prefill's handoff (``kv_transfer_params_output``) comes back with its
  finish, for the Atomesh router to hand to decode; ``kv_transfer_info`` is
  what the router reads of this worker at registration (``pd_handoff``).
* Each engine step's tokens, and their logprobs where a request asked for
  them, go back to Rust in one ``StepSink.push`` from
  CoreManager's output thread, the way the frontend workers' hub flushes a
  step per worker (``frontend_workers.py``).

Rust renders every chat prompt, Jinja templates and the encoders of
DeepSeek-V4.1 and Kimi-K3 alike (``atom/mesh/src/routers/prepare/chat_render.rs``);
Python takes token ids only.

A request is known by the key Rust gives it, not by sequence id: Rust has
registered the key before ``submit`` is called, so no output can arrive for a
request Rust does not know yet.
"""

from __future__ import annotations

import array
import json
import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from atom import SamplingParams, structured_output
from atom.entrypoints.openai.api_server import (
    _coerce_n,
    _metrics_exporter,
    _request_metrics,
    _stream_metrics,
    _validate_context_length,
    _validate_pool_capacity,
)
from atom.entrypoints.openai.chat_encoders import (
    chat_template_source,
    load_custom_message_encoder,
    render_probe_prompt,
    resolve_reasoning_toggle,
    template_takes_mid_system,
)
from atom.entrypoints.openai.fim import resolve_fim_format
from atom.entrypoints.openai.logprobs import TokenBytes, special_token_ids
from atom.entrypoints.openai.model_capabilities import deployment_metadata
from atom.entrypoints.openai.pd_handoff import (
    chunked_receive_refusal,
    is_chunked_receive,
    kv_transfer_info,
)
from atom.entrypoints.openai.protocol import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ChatCompletionRequest,
    check_media_handoff,
)
from atom.entrypoints.openai.reasoning import (
    NO_REASONING,
    ReasoningChannel,
    template_opens_reasoning_implicitly,
)
from atom.entrypoints.openai.reasoning_dialects import resolve_dialect
from atom.entrypoints.openai.serving_chat import normalize_chat_tools, request_tools
from atom.entrypoints.openai.streaming_dispatch import StreamDeliveryTiming
from atom.entrypoints.openai.tool_parser.registry import (
    required_call_channel,
    resolve_tool_call_parser,
)
from atom.model_engine.prefix_block_hashes import PrefixBlockHashes
from atom.model_engine.segment_tokenizer import PrefixEncoding
from atom.structured_output import is_structured
from atom.structured_output.validation import (
    apply_structured_output,
    apply_tool_call_grammar,
    schema_from_format,
)
from atom.utils import envs

logger = logging.getLogger("atom")

PD_SIBLINGS_REFUSAL = (
    "n > 1 on a P/D leg is not served by the Rust frontend: a handoff names one "
    "sequence's KV"
)
# Like gRPC's `EARLY_HANDOFF`: /kv_transfer_info does not offer it here.
EARLY_HANDOFF_REFUSAL = (
    "kv_transfer_params.early_handoff (P/D) is not served by the Rust frontend"
)


class ChatFormat:
    """What admission needs to know of the model's chats, read at startup as
    the OpenAI server reads it: its message encoder (the output cap
    `deployment_metadata` takes), its tool-call format, the reasoning
    channel a structured reply is held after, and what `/v1/messages` and a
    Jinja chat ask of the template (its reasoning switch, whether it takes a
    system message mid-conversation). Rust renders the chats themselves."""

    def __init__(
        self, tokenizer: Any, model: str, tool_call_parser: str | None = None
    ) -> None:
        self.tokenizer = tokenizer
        self.encoder = load_custom_message_encoder(model)
        self.tool_parser_cls = resolve_tool_call_parser(
            tool_call_parser, tokenizer, self.encoder, model=model
        )
        self.checks_tool_call_grammar = self.holds_tool_calls(self.tool_parser_cls)
        # The kwarg that switches the template's reasoning, as the OpenAI
        # server finds it (`resolve_reasoning_toggle`, the encoder's included).
        self.reasoning_toggle = resolve_reasoning_toggle(tokenizer, self.encoder)
        self.takes_mid_system = template_takes_mid_system(tokenizer, self.encoder)
        source = chat_template_source(tokenizer, self.encoder)
        # The template begins its reply inside reasoning with no opener in the
        # prompt: read for the grammar's channel, and by Rust, which refuses
        # a /beta assistant prefix on such a template.
        self.model_starts_in_reasoning = template_opens_reasoning_implicitly(source)
        if not structured_output.available():
            return  # nothing is held: `channel` is never asked
        self.dialect, _ = resolve_dialect(
            source, render_probe_prompt(tokenizer, self.encoder, tools=False) or ""
        )

    @staticmethod
    def holds_tool_calls(tool_parser_cls: Any) -> bool:
        """Whether the OpenAI server can hold a chat's tool calls to their
        schemas: a tool-call format, ATOM_TOOL_CALL_GRAMMAR and the
        structured-output extras (`configure_tool_call_grammar`)."""
        return bool(
            tool_parser_cls is not None
            and envs.ATOM_TOOL_CALL_GRAMMAR
            and structured_output.available()
        )

    def channel(
        self, token_ids: Sequence[int], thinking_switched_off: bool = False
    ) -> ReasoningChannel:
        """How the reply reads its reasoning, as `reasoning_channel` reads it:
        whether it starts inside the channel is read off the prompt's tail,
        as `_chat_completions` reads a prompt given as token ids, or is the
        template's own unless the render switched reasoning off (Rust reads
        the merged template kwargs, `thinking_switched_off`)."""
        tail = self.tokenizer.decode(list(token_ids[-32:])).rstrip()
        marker = self.dialect.prompt_open_marker
        starts_open = bool(marker and tail.endswith(marker))
        implicit = self.model_starts_in_reasoning and not thinking_switched_off
        return ReasoningChannel(
            dialect=self.dialect,
            starts_open=starts_open or implicit,
        )

    def hold_output(
        self,
        engine: Any,
        sampling: SamplingParams,
        chat: dict[str, Any] | None,
        json_schema: str | None,
        token_ids: Sequence[int],
        kv_transfer_params: dict[str, Any] | None,
        thinking_switched_off: bool = False,
    ) -> None:
        """Hold the output to what the OpenAI server holds it to, as
        `_chat_completions` decides it: a chat's `response_format`, or a
        `/generate`'s `json_schema`, to its JSON Schema (`configure_request`);
        failing that, a chat's tool calls to their schemas
        (`configure_tool_call_grammar`; Kimi-K3, with ATOM_TOOL_CALL_GRAMMAR
        and the structured-output backend). Blocks while the workers prepare
        the grammar."""
        request = None
        if chat is not None:
            request = ChatCompletionRequest(
                **{
                    key: chat[key]
                    for key in ("messages", "tools", "tool_choice", "response_format")
                    if chat.get(key) is not None
                }
            )
            request.tools = normalize_chat_tools(request.tools)
            schema = schema_from_format(request.response_format)
        else:
            schema = _schema_of_generate(json_schema)
        config = getattr(engine, "config", None)
        options = {
            "kv_transfer": kv_transfer_params,
            "relaxed_mtp": envs.ATOM_ENABLE_RELAXED_MTP,
        }
        if schema is not None:
            # A raw prompt has no chat template to open a reasoning channel.
            channel = (
                self.channel(token_ids, thinking_switched_off)
                if request
                else NO_REASONING
            )
            apply_structured_output(
                engine,
                self.tokenizer,
                config,
                sampling,
                schema,
                channel,
                parser_cls=self.tool_parser_cls,
                tools=request.tools if request else None,
                tool_choice=request.tool_choice if request else None,
                **options,
            )
        elif request is not None and self.checks_tool_call_grammar:
            apply_tool_call_grammar(
                engine,
                config,
                sampling,
                self.channel(token_ids, thinking_switched_off),
                parser_cls=self.tool_parser_cls,
                tools=request_tools(request),
                tool_choice=request.tool_choice,
                **options,
            )


class TokenBridge:
    """The Python half of ``AtomBridgeRouter``; see the module docstring."""

    def __init__(
        self,
        engine: Any,
        sink: Any,
        tokenizer: Any,
        model: str,
        tool_call_parser: str | None = None,
    ) -> None:
        self.engine = engine
        # Read by Rust (`AtomBridgeRuntime::from_bridge`) to find its sink.
        self.sink = sink
        self._format = ChatFormat(tokenizer, model, tool_call_parser)
        # Read by Rust: hand `submit_batch` every chat's body, whose tool calls
        # may be held to their schemas.
        self.checks_tool_call_grammar = self._format.checks_tool_call_grammar
        # Read by Rust: `thinking` / `reasoning_effort` go to a Jinja template
        # under this kwarg, as `_chat_completions` passes them; JSON
        # `[name, off, on]`, or None where the template has no switch. Rust
        # knows each message encoder's own.
        toggle = None if self._format.encoder else self._format.reasoning_toggle
        self.reasoning_toggle = json.dumps(list(toggle)) if toggle else None
        # What `tool_choice: "required"` holds a chat's output to: the
        # tool-call channel of the model's format, where it defines one (K3's).
        self._required_channel = required_call_channel(
            self._format.tool_parser_cls, tokenizer
        )
        config = getattr(engine, "config", None)
        # Read by Rust: every id that ends an output, which its decode leaves
        # out of the text as the OpenAI server's does.
        self.end_token_ids = list(getattr(config, "end_token_ids", ()) or ())
        # Read by Rust: the tokens per block of the prompt hash chain it hashes
        # for the prefix cache (`submit_batch`'s `block_hashes`); 0, none.
        self.prompt_hash_block_size = (
            getattr(engine.io_processor, "prefix_hash_block_size", 0)
            if envs.ATOM_FRONTEND_PREFIX_HASH
            else 0
        )
        # Read by Rust: the ids a chat's logprobs leave out, as `TokenBytes`.
        self.special_token_ids = sorted(special_token_ids(tokenizer))
        # Built on the first chat that asks for logprobs: whether the
        # tokenizer is one `TokenBytes` reads, as the OpenAI server checks it.
        self._token_bytes = None
        # Read by Rust: how `/beta/completions` writes a `suffix`'s prompt.
        self.fim_markers = fim_markers(tokenizer)
        # Read by Rust: what `/v1/messages` and `/v1/responses` take of the model.
        self.model_defaults = model_defaults(config, self._format)
        self._max_model_len = getattr(config, "max_model_len", None)
        # The OpenAI server's cap, its message encoder's included (V4.1's).
        self._output_limit = deployment_metadata(config, self._format.encoder).get(
            "max_output_tokens"
        )
        # Read by Rust: the `Content-Type` of `metrics`.
        self.metrics_content_type = _metrics_exporter.content_type
        self._lock = threading.Lock()
        # CoreManager has one request thread (the OpenAI server's event loop):
        # its DP and prefix routers are not written for concurrent
        # `add_request`, and before `_input_send_lock` two sends interleaved
        # their ZMQ frames. Rust submits from one thread and aborts from
        # others, so every call into CoreManager goes through this.
        # Preprocessing stays outside.
        self._engine_lock = threading.Lock()
        # key -> the request's sequence ids, until its last sibling finishes.
        self._seq_ids: dict[int, list[int]] = {}
        # Each CoreManager output thread buffers its own step.
        self._local = threading.local()
        engine.core_mgr._flush_stream_batch_fn = self._flush

    # ------------------------------------------------------------------
    # Rust -> Python
    # ------------------------------------------------------------------

    def submit_batch(
        self,
        requests: list[tuple[int, bytes | list[int], dict[str, Any], bytes | None]],
    ) -> list[int | Exception]:
        """Hand tokenized requests to the engine in one ``add_request``; for
        each, how many sequences it made of it (``n``, or 1 where greedy
        sampling collapsed ``n``), or the exception that refused it.

        Rust calls this from one thread with every request queued since its
        last call: the process's one GIL bounds the Rust frontend's
        throughput, and a thread per request spent it handing the GIL over.
        A request is ``(key, token_ids, params, block_hashes)``:

        * ``token_ids``, native-endian 32-bit ints in one ``bytes``, read here
          into the ``array("i")`` a ``Sequence`` keeps (it copies an array of
          its own type in one ``memcpy``); a list is still taken.
        * ``block_hashes``, the prompt's chain as the prefix cache keys it
          (`prefix_hash.chained_block_hashes` of its complete
          ``prompt_hash_block_size`` blocks, seed -1, as little-endian u64s),
          hashed by Rust off the GIL; None, preprocessing hashes it.

        A ``ValueError`` is the request's fault and reaches the client as 400;
        anything else is the server's.
        """
        # Rust reads each request's `seconds_since_arrival` as it builds the
        # batch, just before this call: its arrival is counted back from
        # here, not from its own turn after the requests ahead of it.
        called_at = time.perf_counter()
        results: list[int | Exception] = []
        admitted = []  # (index in results, key, the request's sequences)
        for key, token_ids, params, block_hashes in requests:
            try:
                seqs = self._admit(key, token_ids, params, block_hashes, called_at)
            except Exception as exc:  # noqa: BLE001 - goes to its own client
                results.append(exc)
                continue
            admitted.append((len(results), key, seqs))
            results.append(len(seqs))
        if admitted:
            self._add(admitted, results)
        return results

    def submit(
        self, key: int, token_ids: bytes | list[int], params: dict[str, Any]
    ) -> int:
        """One request through ``submit_batch``, raising what refuses it."""
        (result,) = self.submit_batch([(key, token_ids, params, None)])
        if isinstance(result, Exception):
            raise result
        return result

    def abort(self, keys: list[int]) -> None:
        """Stop the requests behind ``keys``; a finished or unknown key is a no-op."""
        for key in keys:
            with self._lock:
                seq_ids = self._seq_ids.pop(key, None)
            if not seq_ids:
                continue
            for seq_id in seq_ids:
                try:
                    with self._engine_lock:
                        self.engine.core_mgr.abort_request(seq_id)
                except (AttributeError, KeyError, RuntimeError, ValueError) as exc:
                    logger.debug("abort_request(%s): %s", seq_id, exc)
            self._forget(seq_ids)

    def kv_transfer_info(self) -> str:
        """``GET /kv_transfer_info``, as JSON."""
        # Early handoff is the OpenAI server's NDJSON prefill answer, which
        # this frontend does not write: not offered, and refused if asked.
        return json.dumps(
            kv_transfer_info(self.engine.config, offers_early_handoff=False)
        )

    def is_healthy(self) -> bool:
        return bool(self.engine.core_mgr.is_healthy())

    def metrics(self) -> bytes:
        """``GET /metrics``: the OpenAI server's series (`AtomMetricsExporter`,
        `RequestMetrics`, `StreamMetrics`, the same instruments), the engine's
        snapshot taken as the scrape comes rather than on a timer."""
        try:
            _metrics_exporter.update(self.engine.get_metrics_statistics())
        except Exception:
            _metrics_exporter.record_refresh_error()
            logger.warning("Failed to refresh Prometheus metrics", exc_info=True)
        return _metrics_exporter.render()

    def engine_route(self, path: str) -> tuple[int, str]:
        """One of the OpenAI server's routes that read the engine
        (`/start_profile`, `/stop_profile`, `/debug/mtp_stats`,
        `/debug/cache_stats`), answered as it answers it: the status and the
        JSON body, a failure a 500 with its `detail`."""
        answer, failure = {
            "/start_profile": (self._start_profile, "Failed to start profiling"),
            "/stop_profile": (self._stop_profile, "Failed to stop profiling"),
            "/debug/mtp_stats": (
                self.engine.get_mtp_statistics,
                "Failed to get MTP statistics",
            ),
            "/debug/cache_stats": (
                self.engine.get_cache_statistics,
                "Failed to get cache statistics",
            ),
        }[path]
        try:
            return 200, json.dumps(answer())
        except Exception as exc:
            logger.exception(failure)
            return 500, json.dumps({"detail": f"{failure}: {exc!s}"})

    def _start_profile(self) -> dict[str, Any]:
        self.engine.start_profile()
        return {"status": "success", "message": "Profiling started"}

    def _stop_profile(self) -> dict[str, Any]:
        traces = self.engine.stop_profile()
        return {
            "status": "success",
            "message": "Profiling stopped. Trace files generated.",
            "traces": traces,
        }

    def close(self) -> bool:
        self.engine.core_mgr._flush_stream_batch_fn = None
        return True

    # ------------------------------------------------------------------
    # Engine -> Rust
    # ------------------------------------------------------------------

    def _callback(self, key: int, index: int, series: _RequestSeries):
        local = self._local

        def record(request_output: Any) -> None:
            pending = getattr(local, "pending", None)
            if pending is None:
                pending = local.pending = []
            tokens = list(request_output.output_tokens or ())
            series.record(len(tokens))
            pending.append(
                (
                    key,
                    index,
                    tokens,
                    bool(request_output.finished),
                    request_output.finish_reason,
                    request_output.num_cached_tokens or 0,
                    _handoff(request_output),
                    request_output.logprobs,
                )
            )
            if request_output.finished:
                self._finish(key, request_output.request_id)

        return record

    def _flush(self) -> None:
        """One push per output thread per step (CoreManager calls this).

        A push that fails would lose the step for good -- and with it any
        finish, leaving those streams open forever -- since CoreManager only
        logs the error. Its requests are ended with an error instead, and
        stopped in the engine.
        """
        pending = getattr(self._local, "pending", None)
        if not pending:
            return
        self._local.pending = None
        try:
            self.sink.push(pending)
        except Exception as exc:
            keys = sorted({output[0] for output in pending})
            logger.exception("TokenBridge: lost an engine step for keys %s", keys)
            self.sink.fail(keys, f"lost an engine step: {exc}")
            # `abort` forgets the keys before it stops anything, so a flush the
            # abort itself triggers finds nothing more of theirs to stop.
            self.abort(keys)

    def _finish(self, key: int, seq_id: int) -> None:
        with self._lock:
            seq_ids = self._seq_ids.get(key)
            if seq_ids is not None and seq_id in seq_ids:
                seq_ids.remove(seq_id)
                if not seq_ids:
                    del self._seq_ids[key]
        self._forget([seq_id])

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------

    def _admit(
        self,
        key: int,
        token_ids: bytes | list[int],
        params: dict[str, Any],
        block_hashes: bytes | None,
        called_at: float,
    ) -> list:
        """The request's sequences, preprocessed, fit to the context and known
        by ``key``; not yet in CoreManager. ``called_at``: when its batch
        reached ``submit_batch`` (``perf_counter``)."""
        if isinstance(token_ids, bytes):
            packed, token_ids = token_ids, array.array("i")
            token_ids.frombytes(packed)
        series = _RequestSeries(
            called_at - (params.get("seconds_since_arrival") or 0.0),
            bool(params.get("stream")),
        )
        sampling = self._sampling_params(params)
        kv_transfer_params = self._kv_transfer_params(params.get("kv_transfer_params"))
        if kv_transfer_params is not None and sampling.n > 1:
            # Each sibling would hold a transfer of its own, and the response
            # names one handoff: the others' KV would wait for a decode that
            # never comes.
            raise ValueError(PD_SIBLINGS_REFUSAL)
        if sampling.logprobs:
            self._check_logprobs(sampling, kv_transfer_params, params)
        chat = json.loads(params["chat"]) if params.get("chat") else None
        if chat is not None or params.get("json_schema") is not None:
            self._format.hold_output(
                self.engine,
                sampling,
                chat,
                params.get("json_schema"),
                token_ids,
                kv_transfer_params,
                bool(params.get("thinking_switched_off")),
            )
        prompt = token_ids
        if block_hashes is not None:
            # Shipped as it is where it fits the sequence (block size, seed,
            # length: `ship_prompt_hash_chain`), hashed again where not.
            prompt = PrefixEncoding(
                token_ids,
                PrefixBlockHashes(
                    self.prompt_hash_block_size, -1, len(token_ids), block_hashes
                ),
            )
        # The session lineage the OpenAI server reads from the same headers
        # (`_get_dp_session_affinity_ids`), and only with the same switch.
        affinity = envs.ATOM_DP_SESSION_AFFINITY
        seqs = self.engine.io_processor.preprocess_fanout(
            prompt,
            sampling,
            stream_callbacks=[
                self._callback(key, i, series) for i in range(sampling.n)
            ],
            kv_transfer_params=kv_transfer_params,
            parent_request_id=params.get("request_id"),
            data_parallel_rank=params.get("data_parallel_rank"),
            dp_session_id=params.get("dp_session_id") if affinity else None,
            dp_parent_session_id=(
                params.get("dp_parent_session_id") if affinity else None
            ),
        )
        try:
            for seq in seqs:
                self._fit_context(seq, sampling)
        except BaseException:
            self._forget([seq.id for seq in seqs])
            raise
        with self._lock:
            self._seq_ids[key] = [seq.id for seq in seqs]
        return seqs

    def _add(self, admitted: list, results: list) -> None:
        """``admitted``'s sequences into CoreManager in one ``add_request``,
        a refused request's exception into ``results``.

        CoreManager refuses a call with a ``ValueError`` (a DP rank out of
        range, a grammar it cannot hold) before it routes or sends any of it,
        so the requests then go again one by one, and only the one at fault
        fails. Any other error may come after some were sent (CoreManager
        rolls back only the DP ranks it had not sent to yet): it fails them
        all, as it failed the one request a call used to carry, and aborts
        them, so none that reached an engine keeps generating and holding its
        KV for a client that was told it failed.

        A structured sequence is bound to its grammar on the workers first
        (``bind_structured``, an RPC), outside ``_engine_lock``, so neither
        another thread's submits nor an abort wait on it; Rust submits a
        request that may be held alone, on a thread of its own."""
        failure = None
        try:
            core_mgr = self.engine.core_mgr
            batch = [seq for _, _, seqs in admitted for seq in seqs]
            if any(is_structured(seq) for seq in batch):
                structured = core_mgr.bind_structured(batch)
                with self._engine_lock:
                    core_mgr.add_bound_request(batch, structured)
            else:
                with self._engine_lock:
                    core_mgr.add_request(batch)
            return
        except ValueError as exc:
            if len(admitted) == 1:
                failure = exc
        except Exception as exc:  # noqa: BLE001 - goes to every client
            failure = exc
        for index, key, seqs in admitted:
            error = failure
            if error is None:
                try:
                    with self._engine_lock:
                        self.engine.core_mgr.add_request(seqs)
                    continue
                except Exception as exc:  # noqa: BLE001 - goes to its own client
                    error = exc
            # Also forgets it; a sequence no engine took is a no-op there.
            self.abort([key])
            results[index] = error

    def _kv_transfer_params(self, sent: str | None) -> dict[str, Any] | None:
        """A P/D leg's handoff as JSON, refused as the OpenAI server refuses
        it (`_validate_kv_transfer_params`) before it is enqueued. Rust has
        taken the prompt's ids out of it (they are the prompt it submits)."""
        if not sent:
            return None
        params = json.loads(sent)
        if params.get("early_handoff"):
            raise ValueError(EARLY_HANDOFF_REFUSAL)
        if is_chunked_receive(params):
            refusal = chunked_receive_refusal(params, self.engine.config)
            if refusal is not None:
                raise ValueError(refusal)
        check_media_handoff(params, self._max_model_len)
        return params

    def _sampling_params(self, params: dict[str, Any]) -> SamplingParams:
        max_tokens = params.get("max_tokens")
        max_tokens_is_default = max_tokens is None
        if max_tokens_is_default:
            max_tokens = DEFAULT_MAX_TOKENS
        if self._output_limit is not None and max_tokens > self._output_limit:
            if not max_tokens_is_default:
                raise ValueError(
                    f"max_tokens must be <= {self._output_limit} for this deployment"
                )
            max_tokens = self._output_limit
        temperature = _or(params.get("temperature"), DEFAULT_TEMPERATURE)
        return SamplingParams(
            temperature=temperature,
            n=_coerce_n(params.get("n"), temperature),
            top_k=_or(params.get("top_k"), DEFAULT_TOP_K),
            top_p=_or(params.get("top_p"), DEFAULT_TOP_P),
            max_tokens=max_tokens,
            max_tokens_is_default=max_tokens_is_default,
            stop_strings=params.get("stop") or None,
            ignore_eos=bool(params.get("ignore_eos", False)),
            logprobs=bool(params.get("logprobs")),
            top_logprobs=params.get("top_logprobs") or 0,
            required_channel=(
                self._required_channel if params.get("tool_choice_required") else None
            ),
        )

    def _check_logprobs(
        self,
        sampling: SamplingParams,
        kv_transfer_params: dict[str, Any] | None,
        params: dict[str, Any],
    ) -> None:
        """Refuse logprobs as the OpenAI server refuses them: on a deployment
        or P/D leg that cannot compute them, and on a chat whose tokenizer
        `TokenBytes` cannot read (Rust writes a chat's logprobs from each
        token's bytes, as `logprobs.py` does)."""
        sampling.validate_logprob_options(
            getattr(self.engine, "config", None), kv_transfer=kv_transfer_params
        )
        if params.get("chat_logprobs") and self._token_bytes is None:
            self._token_bytes = TokenBytes(self._format.tokenizer)

    def _fit_context(self, seq: Any, sampling: SamplingParams) -> None:
        """As the OpenAI server's ``_validate_sequence_context_length``."""
        limit = self._max_model_len
        if sampling.max_tokens_is_default and limit is not None:
            remaining = limit - seq.num_prompt_tokens
            if remaining <= 0:
                raise ValueError("The prompt leaves no context space for output tokens")
            seq.max_tokens = min(seq.max_tokens, remaining)
        _validate_context_length(seq.num_prompt_tokens, seq.max_tokens, limit)
        _validate_pool_capacity(
            seq.num_prompt_tokens,
            getattr(self.engine.core_mgr, "max_pool_tokens", None),
        )

    def _forget(self, seq_ids: list[int]) -> None:
        """Drop what preprocessing recorded of the sequences: the request, and
        the request-id maps a request id given for ``n == 1`` fills (only the
        offline ``postprocess`` pops those)."""
        io = self.engine.io_processor
        to_external = getattr(io, "_internal_to_external", {})
        to_internal = getattr(io, "_external_to_internal", {})
        for seq_id in seq_ids:
            io.requests.pop(seq_id, None)
            external = to_external.pop(seq_id, None)
            if external is not None and to_internal.get(external) == seq_id:
                del to_internal[external]


class _RequestSeries:
    """A request's share of the OpenAI server's per-request series, read off
    the engine steps it is handed: its time to first token from its arrival
    at the router (`RequestMetrics`, once however many siblings it has) and,
    streamed, its inter-token latency (`StreamMetrics`). Rust detokenizes and
    writes the SSE, so a step is timed as it leaves for Rust, not as its
    text reaches the client."""

    __slots__ = ("arrived_at", "delivery", "first_token_seen", "streaming")

    def __init__(self, arrived_at: float, streaming: bool) -> None:
        self.arrived_at = arrived_at
        self.streaming = streaming
        self.first_token_seen = False
        self.delivery = StreamDeliveryTiming()

    def record(self, num_new_tokens: int) -> None:
        if not num_new_tokens:
            return
        if not self.first_token_seen:
            self.first_token_seen = True
            _request_metrics.observe_time_to_first_token(
                time.perf_counter() - self.arrived_at, self.streaming
            )
        if self.streaming:
            self.delivery.record(
                num_new_tokens, _stream_metrics.observe_inter_token_latency
            )


def _schema_of_generate(json_schema: str | None) -> str | None:
    """A `/generate`'s `sampling_params.json_schema` (a JSON Schema as text),
    checked as a response format's."""
    if json_schema is None:
        return None
    return schema_from_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "json_schema", "schema": json.loads(json_schema)},
        }
    )


def fim_markers(tokenizer: Any) -> tuple[str, str, str] | None:
    """The model's fill-in-the-middle markers (`resolve_fim_format`) as Rust
    writes the prompt: what opens the prefix, the hole and the end. Rust
    encodes without special tokens, so the BOS the OpenAI server's ids start
    with -- written by the format, or added by the tokenizer -- opens it."""
    fim = resolve_fim_format(tokenizer)
    if fim is None:
        return None
    bos = fim.bos
    token = getattr(tokenizer, "bos_token", None)
    if (
        not bos
        and token
        and tokenizer.encode("")[:1] == [tokenizer.get_vocab().get(token)]
    ):
        bos = token
    return bos + fim.begin, fim.hole, fim.end


def model_defaults(config: Any, chat_format: ChatFormat) -> str:
    """What the OpenAI server's `/v1/messages` and `/v1/responses` read of
    the model, as JSON: the template's reasoning switch, whether it takes a
    system message inside the conversation (else a message's fold into user
    turns), whether it begins its reply inside reasoning with no opener
    (`/beta` refuses an assistant prefix there), and the `generation_config`
    sampling both fall back on."""
    generation = getattr(config, "generation_config", None)
    sampling = {
        name: getattr(generation, name, None)
        for name in ("temperature", "top_p", "top_k")
    }
    return json.dumps(
        {
            "reasoning_toggle": chat_format.reasoning_toggle,
            "takes_mid_system": chat_format.takes_mid_system,
            "starts_in_reasoning": chat_format.model_starts_in_reasoning,
            **{name: value for name, value in sampling.items() if value is not None},
        }
    )


def _or(value: Any, default: Any) -> Any:
    return default if value is None else value


def _handoff(request_output: Any) -> str | None:
    """A finished prefill's handoff for its decode, as JSON; None otherwise."""
    if not request_output.finished:
        return None
    handoff = getattr(request_output, "kv_transfer_params_output", None)
    return json.dumps(handoff) if handoff else None
