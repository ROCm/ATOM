# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pydantic request/response models for the OpenAI-compatible API."""

import array
import base64
import binascii
import json
import logging
import sys
import time
import zlib
from typing import Annotated, Any

import msgspec
import numpy as np
from fastapi import HTTPException
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PlainSerializer,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from atom.model_engine.request import server_abort

from .sse import data_frame

# ============================================================================
# Constants
# ============================================================================

DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = -1
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 8192
CHAT_COMPLETION_OBJECT = "chat.completion"
CHAT_COMPLETION_CHUNK_OBJECT = "chat.completion.chunk"
TEXT_COMPLETION_OBJECT = "text_completion"
STREAM_DONE_MESSAGE = "data: [DONE]\n\n"


# Valid OpenAI ``tool_choice`` string values and the function-name constraint.
# Spec-level (not model-specific): the same for every model served.
TOOL_CHOICE_VALUES = frozenset({"auto", "none", "required"})


def validate_max_tokens(max_tokens: int) -> int:
    """Return a valid generation limit or raise a client-facing error."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
    return max_tokens


#: Validate token IDs with pydantic-core, avoiding a Python loop.
PromptTokenIds = list[NonNegativeInt]
_PROMPT_TOKEN_IDS_ADAPTER = TypeAdapter(PromptTokenIds)


def pack_token_ids(ids: Any) -> Any:
    """A list of token ids as ``array("i")``, the type a ``Sequence`` stores.

    A request carries its whole prompt's ids for as long as it is in flight,
    and a gen-2 GC pass visits every element of a list, delivering no output
    meanwhile. A pass visits an array's type only. Ids `PromptTokenIds`
    converts (``5.0``, ``"5"``) are packed converted. An id an int32 cannot
    hold raises ValueError. Anything else is returned as it came;
    `resolve_prompt_token_ids` refuses malformed ids.
    """
    if not isinstance(ids, list) or not ids:
        return ids
    try:
        try:
            return array.array("i", ids)
        except TypeError:
            return array.array("i", _PROMPT_TOKEN_IDS_ADAPTER.validate_python(ids))
    except ValidationError:
        return ids
    except OverflowError as e:
        raise ValueError("a prompt token id does not fit in an int32") from e


def _dump_token_ids(ids: Any) -> Any:
    return ids.tolist() if isinstance(ids, array.array) else ids


def _dump_kv_transfer_params(params: dict[str, Any]) -> dict[str, Any]:
    return {key: _dump_token_ids(value) for key, value in params.items()}


def _pack_request_ids(ids: Any) -> Any:
    """`pack_token_ids` for a request field, refusing a negative id.

    The sign is checked on the array: constraining each id of a long prompt
    takes milliseconds of the event loop.
    """
    ids = pack_token_ids(ids)
    if isinstance(ids, array.array) and np.frombuffer(ids, np.int32).min() < 0:
        raise ValueError("a prompt token id must be non-negative")
    return ids


# A request's JSON token ids: validated as a list, held packed, dumped as a list.
_PACK, _UNPACK = AfterValidator(_pack_request_ids), PlainSerializer(_dump_token_ids)
PackedPromptTokenIds = Annotated[list[int], _PACK, _UNPACK]
# `api_server._validate_kv_transfer_params` packs the ids they may echo.
KvTransferParams = Annotated[dict[str, Any], PlainSerializer(_dump_kv_transfer_params)]


def check_media_handoff(
    kv_transfer_params: dict[str, Any], max_model_len: int | None
) -> None:
    """Reject an image handoff key out of range.

    `cache_seed` roots a 64-bit prefix hash chain; `mrope_position_delta`
    moves decode positions, which must stay within the context.
    """
    if "cache_seed" in kv_transfer_params:
        seed = kv_transfer_params["cache_seed"]
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError(
                "kv_transfer_params['cache_seed'] must be an integer in [0, 2**64)"
            )
    if "mrope_position_delta" in kv_transfer_params:
        delta = kv_transfer_params["mrope_position_delta"]
        if type(delta) is not int or (
            max_model_len is not None and abs(delta) > max_model_len
        ):
            raise ValueError(
                "kv_transfer_params['mrope_position_delta'] must be an integer "
                f"no larger in magnitude than max_model_len ({max_model_len})"
            )


def resolve_prompt_token_ids(
    prompt_token_ids: PromptTokenIds | array.array | None,
    kv_transfer_params: dict[str, Any] | None,
) -> PromptTokenIds | array.array | None:
    """Resolve IDs from the top-level field or vLLM-compatible PD metadata.

    On a chat decode leg whose prefill kept the image, these are the
    prefill's ids, image placeholders expanded. Reject empty lists and
    conflicting IDs between the two locations. IDs a request holds packed
    (`pack_token_ids`) are returned as they are.
    """
    from_kv = (kv_transfer_params or {}).get("prompt_token_ids")
    if prompt_token_ids is None and from_kv is None:
        return None

    if from_kv is not None:
        # No field validates these ids; the sign check boxes none of them.
        if (
            not isinstance(from_kv, array.array)
            or np.frombuffer(from_kv, np.int32).min() < 0
        ):
            try:
                from_kv = pack_token_ids(
                    _PROMPT_TOKEN_IDS_ADAPTER.validate_python(_dump_token_ids(from_kv))
                )
            except ValidationError as e:
                raise ValueError(
                    "kv_transfer_params['prompt_token_ids'] must be a list of "
                    f"non-negative integers: {e.errors()[0]['msg']}"
                ) from e
        # Packed on both sides: an array never equals a list.
        if prompt_token_ids is not None and from_kv != pack_token_ids(prompt_token_ids):
            raise ValueError(
                "prompt_token_ids and kv_transfer_params['prompt_token_ids'] "
                "disagree; a request cannot carry two different prompts"
            )

    ids = prompt_token_ids if prompt_token_ids is not None else from_kv
    if not ids:
        raise ValueError("prompt_token_ids was given but is empty")
    return ids


#: P/D wire form of a pre-tokenized prompt: one JSON string instead of a JSON
#: list of 100K+ ints, the base64 of ``array("I", ids).tobytes()`` (uint32,
#: little-endian). Read with ATOM_PROMPT_IDS_B64=1, the default; with "0" it
#: is ignored, like any unknown field.
PROMPT_TOKEN_IDS_B64 = "prompt_token_ids_b64"
_INT32_MAX = 2**31 - 1
assert array.array("i").itemsize == 4
_logger = logging.getLogger(__name__)
_b64_ignored_warned = False


def decode_prompt_token_ids_b64(text: str) -> array.array:
    """``prompt_token_ids_b64`` -> ``array("i")``: the type a ``Sequence``
    stores, so admission copies it with one memcpy, never through a list.

    Raises ValueError for malformed base64, an empty or ragged buffer, and ids
    a Sequence's int32 storage cannot hold.
    """
    if not isinstance(text, str):
        # ValueError, not TypeError: pydantic turns it into a 422.
        raise ValueError(  # noqa: TRY004
            f"{PROMPT_TOKEN_IDS_B64} must be a base64 string"
        )
    try:
        raw = msgspec.convert(text, bytes)
    except (msgspec.ValidationError, UnicodeEncodeError):
        # Keep the stdlib's padding compatibility and precise 422 diagnostics.
        try:
            raw = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValueError(f"{PROMPT_TOKEN_IDS_B64} is not valid base64: {e}") from e
    if not raw or len(raw) % 4:
        raise ValueError(
            f"{PROMPT_TOKEN_IDS_B64} must encode a non-empty whole number of "
            "uint32 ids"
        )
    wide = np.frombuffer(raw, dtype="<u4")
    if int(wide.max()) > _INT32_MAX:
        raise ValueError(f"{PROMPT_TOKEN_IDS_B64} holds an id above int32")
    ids = array.array("i")
    ids.frombytes(raw)
    if sys.byteorder != "little":
        ids.byteswap()
    return ids


#: Beside the ids a prefill echoes that way (ATOM_PD_ECHO_IDS_B64), their CRC-32.
PROMPT_TOKEN_IDS_CRC32 = "prompt_token_ids_crc32"
#: Every `kv_transfer_params` entry such an echo, or one as a list, consists of.
ECHOED_PROMPT_IDS = frozenset(
    ("prompt_token_ids", PROMPT_TOKEN_IDS_B64, PROMPT_TOKEN_IDS_CRC32)
)


def pack_echoed_prompt_ids(ids: array.array) -> dict[str, Any]:
    """The prompt ids a prefill echoes to decode, as `kv_transfer_params`
    entries the PD router hands on unread."""
    return {
        PROMPT_TOKEN_IDS_B64: base64.b64encode(ids).decode("ascii"),
        PROMPT_TOKEN_IDS_CRC32: zlib.crc32(ids),
    }


def unpack_echoed_prompt_ids(kv_transfer_params: dict[str, Any]) -> None:
    """Replace the entries of `pack_echoed_prompt_ids` by ``prompt_token_ids``.

    Ids that do not decode, or are not those the CRC was taken of, are dropped:
    decode then renders and tokenizes the prompt itself, as it does for a
    prefill that echoes none.
    """
    text = kv_transfer_params.pop(PROMPT_TOKEN_IDS_B64)
    crc = kv_transfer_params.pop(PROMPT_TOKEN_IDS_CRC32, None)
    try:
        ids = decode_prompt_token_ids_b64(text)
        if zlib.crc32(ids) != crc:
            raise ValueError(f"{PROMPT_TOKEN_IDS_B64} does not match its CRC-32")
    except ValueError as e:
        _logger.warning("The prefill's prompt ids are dropped, decode renders: %s", e)
    else:
        kv_transfer_params["prompt_token_ids"] = ids


# The leave reasons that mean the model ended the output itself: its EOS, one
# of the request's stop sequences, or one of the model's stop tokens
# (`stop_<token_id>`), and `stop`, the same fact in OpenAI's words. Every other
# reason -- `max_tokens`, `aborted`, `unschedulable: ...`, `server_abort: ...`
# -- cut it off.
MODEL_STOP_REASONS = ("eos", "stop", "stop_sequence")
STOP_TOKEN_REASON_PREFIX = "stop_"


class ServerAborted(HTTPException):
    """The server ended the request itself (`request.server_abort`): the
    client is answered 503 and why, not a completion cut short."""

    def __init__(self, why: str):
        super().__init__(status_code=503, detail=f"Request aborted: {why}")

    def __str__(self) -> str:
        return self.detail


def raise_for_server_abort(finish_reason) -> None:
    why = server_abort(finish_reason)
    if why is not None:
        raise ServerAborted(why)


def server_aborted_frames(exc: ServerAborted) -> str:
    """What ends an OpenAI stream whose request the server ended."""
    error = {"type": "server_error", "code": "server_abort", "message": str(exc)}
    return data_frame({"error": error}) + STREAM_DONE_MESSAGE


def ended_by_stop(finish_reason: str | None) -> bool:
    """Did the model end its output itself, rather than being cut off?"""
    return finish_reason is not None and (
        finish_reason in MODEL_STOP_REASONS
        or finish_reason.startswith(STOP_TOKEN_REASON_PREFIX)
    )


def openai_stop_reason(finish_reason: str | None) -> str | None:
    """The engine's leave reason as OpenAI spells it.

    The engine says `eos` / `max_tokens` / `stop_sequence` / `stop_<token_id>`
    / `aborted` / `unschedulable: ...` (`server_abort: ...` never gets here:
    `raise_for_server_abort`); OpenAI clients understand only `stop` /
    `length` / `tool_calls`. `stop_<token_id>` is an ordinary end of turn --
    any model declaring more than one EOS reaches it in normal operation.

    Named for the vocabulary it maps *into*, and paired with
    `api_server.anthropic_stop_reason`. Two functions rather than one with a
    mode: the two vocabularies share no member, so chaining them would send
    every reason to the other's default.
    """
    if finish_reason is None:
        return None
    if ended_by_stop(finish_reason):
        return "stop"
    if finish_reason in ("length", "tool_calls"):
        return finish_reason
    if finish_reason in ("max_tokens", "max_new_tokens"):
        return "length"
    return "stop"


def openai_stop_reason_with_calls(engine_reason: str | None, has_calls: bool) -> str:
    """The reason to report when a call was parsed and the engine had its own.

    `length` outranks `tool_calls`, because they answer different questions
    and only one of them is a warning: `tool_calls` says "act on this", and
    `length` says "this is not all of it". A response cut off mid-call parses
    to a call with a silently truncated argument value -- every format's
    unclosed-region branch exists to salvage exactly that -- and reporting
    `tool_calls` for it told the client to run a tool with half its arguments
    and no indication anything was missing. OpenAI reports `length` for a
    truncated response whatever else is in it.
    """
    normalized = openai_stop_reason(engine_reason)
    if normalized == "length":
        return "length"
    return "tool_calls" if has_calls else (normalized or "stop")


# ============================================================================
# Request Models
# ============================================================================


def _fix_invalid_json_escapes(s: str) -> str:
    """Fix invalid JSON escapes in model-generated tool-call arguments.

    Models occasionally produce invalid escape sequences like ``\\k`` or
    ``\\p`` in function.arguments JSON. ``json.loads`` rejects these. This
    helper doubles any backslash not followed by a valid JSON escape char.
    """
    _VALID = frozenset('"\\bfnrtu/')
    out: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\":
            if i + 1 >= len(s):
                out.append("\\\\")
                i += 1
            elif s[i + 1] == "\\":
                out.append("\\\\")
                i += 2
            elif s[i + 1] in _VALID:
                out.append("\\")
                out.append(s[i + 1])
                i += 2
            else:
                out.append("\\\\")
                out.append(s[i + 1])
                i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _normalize_tool_call_arguments(tool_calls: Any) -> Any:
    """Deserialize ``function.arguments`` from a JSON string to a mapping.

    OpenAI clients send tool-call arguments as a JSON *string*, but chat
    templates (Qwen3 qwen3_coder/qwen3_xml, Hermes, etc.) iterate
    ``tool_call.arguments.items()`` and require a mapping. Mirrors how vLLM and
    SGLang deserialize arguments before applying the chat template. Skipped for
    templates that take the string (Kimi-K3, DeepSeek-R1/V3, DeepSeek-V3.2 /
    V4's encoders); see
    ``preserve_tool_call_arguments`` in ``api_server``.
    """
    if not isinstance(tool_calls, list):
        return tool_calls
    normalized = []
    for tc in tool_calls:
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
            fn = dict(tc["function"])
            if isinstance(fn.get("arguments"), str):
                raw = fn["arguments"]
                try:
                    fn["arguments"] = json.loads(raw)
                except (ValueError, TypeError):
                    try:
                        fn["arguments"] = json.loads(_fix_invalid_json_escapes(raw))
                    except (ValueError, TypeError):
                        fn["arguments"] = {"_raw": raw}
            tc = {**tc, "function": fn}
        normalized.append(tc)
    return normalized


class ChatMessage(BaseModel):
    """Represents a single chat message."""

    role: str
    content: str | list[dict[str, Any]] | None = None

    model_config = ConfigDict(extra="allow")

    def get_content_text(self) -> str:
        """Extract text content, handling both string and multimodal content parts."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        # OpenAI multimodal format: [{"type": "text", "text": "..."}, ...]
        parts = []
        for part in self.content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "\n".join(parts)

    def to_template_dict(
        self,
        *,
        preserve_content: bool = False,
        preserve_tool_call_arguments: bool = False,
    ) -> dict[str, Any]:
        """Convert to dict for chat template, preserving tool-related fields.

        Returns a dict with role, content, and any extra fields (tool_calls,
        tool_call_id, name, reasoning_content, tools) that the chat template needs.
        ``preserve_tool_call_arguments`` keeps ``function.arguments`` strings
        as sent, for templates that take them as strings (Kimi-K3 renders them
        verbatim, DeepSeek-R1/V3 concatenate them).
        """
        d: dict[str, Any] = {
            "role": self.role,
            "content": self.content if preserve_content else self.get_content_text(),
        }
        # Preserve extra fields needed by chat templates (e.g. Kimi-K2/K3).
        # "tools" carries K3 dynamically-loaded tools declared inside a system
        # message; encoding_k3.build_chat_segments renders them per-message.
        extras = self.model_extra or {}
        for key in ("tool_calls", "tool_call_id", "name", "reasoning_content", "tools"):
            if key in extras:
                d[key] = (
                    _normalize_tool_call_arguments(extras[key])
                    if key == "tool_calls" and not preserve_tool_call_arguments
                    else extras[key]
                )
        return d


class ChatCompletionRequest(BaseModel):
    """Request model for chat completions (OpenAI-compatible)."""

    model_config = {"extra": "ignore"}

    model: str | None = None
    messages: list[ChatMessage] | None = None
    prompt: list[ChatMessage] | None = None  # Accept 'prompt' as alias
    temperature: float | None = DEFAULT_TEMPERATURE
    top_k: int | None = DEFAULT_TOP_K
    top_p: float | None = DEFAULT_TOP_P
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    max_completion_tokens: int | None = None
    stop: list[str] | None = None
    ignore_eos: bool | None = False
    stream: bool | None = False
    stream_options: dict[str, Any] | None = None
    logprobs: Annotated[bool, Field(strict=True)] | None = False
    top_logprobs: Annotated[int, Field(strict=True, ge=0, le=20)] | None = None
    seed: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    # Tool calling
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None  # "auto", "none", "required", or {function: {name}}
    # Structured output: {"type": "text"|"json_object"|"json_schema", ...}
    response_format: dict[str, Any] | None = None
    # V4.1 also accepts an exact integer budget; bool/float coercion is invalid.
    reasoning_effort: str | Annotated[int, Field(strict=True, ge=1, le=100)] | None = (
        None
    )
    # K3 thinking control (sent by clients via extra_body):
    # {"type": "enabled"|"disabled", "keep": "all", "effort": "low"|"high"|"max"}.
    # Without this field pydantic (extra="ignore") silently drops it, so effort
    # never reaches the template and the streaming reasoning gate never fires.
    thinking: dict[str, Any] | None = None
    # Accepted for compatibility, not actively used:
    presence_penalty: float | None = 0.0
    frequency_penalty: float | None = 0.0
    n: int | None = 1
    # Optional KV-transfer metadata for P/D disaggregation.
    kv_transfer_params: KvTransferParams | None = None
    # Where an encoder-only server keeps this request's image embeddings.
    ec_transfer_params: dict[str, Any] | None = None
    data_parallel_rank: int | None = None
    # Pre-tokenized prompt (an image decode leg's has its prefill's image
    # placeholders expanded); messages are still required and validated.
    prompt_token_ids: PackedPromptTokenIds | None = None
    # The same prompt as base64(uint32 LE); see `decode_prompt_token_ids_b64`.
    # Never dumped: decoded into `_b64_prompt_ids` and dropped. `Any`, so with
    # ATOM_PROMPT_IDS_B64=0 no value is refused that was ignored before.
    prompt_token_ids_b64: Any = Field(default=None, exclude=True, repr=False)
    # Echo prompt IDs in non-streaming responses, including n > 1.
    return_token_ids: bool | None = None
    _b64_prompt_ids: array.array | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _decode_prompt_token_ids_b64(self):
        encoded = self.prompt_token_ids_b64
        if encoded is None:
            return self
        from atom.utils import envs

        if not envs.ATOM_PROMPT_IDS_B64:
            # Off: the field is ignored, as before it was declared.
            global _b64_ignored_warned
            if not _b64_ignored_warned:
                _b64_ignored_warned = True
                _logger.warning(
                    "%s ignored: set ATOM_PROMPT_IDS_B64=1 to read it; "
                    "requests fall back to their other prompt fields",
                    PROMPT_TOKEN_IDS_B64,
                )
            self.prompt_token_ids_b64 = None
            return self
        ids = decode_prompt_token_ids_b64(encoded)
        if self.prompt_token_ids is not None and self.prompt_token_ids != ids:
            raise ValueError(
                f"prompt_token_ids and {PROMPT_TOKEN_IDS_B64} disagree; "
                "a request cannot carry two different prompts"
            )
        self._b64_prompt_ids = ids
        self.prompt_token_ids_b64 = None
        return self

    def prompt_ids_from_b64(self) -> bool:
        """True when this request's prompt came as ``prompt_token_ids_b64``."""
        return self._b64_prompt_ids is not None

    def get_prompt_token_ids(
        self, media_decode_leg: bool = False
    ) -> PromptTokenIds | array.array | None:
        """This request's pre-tokenized prompt, or None to render+tokenize.

        ``media_decode_leg``: a remote-prefill leg whose messages carry media.
        Its ``prompt_token_ids_b64`` is the client body's, forwarded unchanged,
        with the image placeholders not expanded; the prompt is the prefill's
        expanded ids in ``kv_transfer_params``. The b64 ids are not used then,
        nor compared with those, which would always disagree.
        """
        if self._b64_prompt_ids is not None and not media_decode_leg:
            top = self._b64_prompt_ids
        else:
            top = self.prompt_token_ids
        return resolve_prompt_token_ids(top, self.kv_transfer_params)

    def get_max_tokens(self) -> int:
        """Return the effective generation cap for OpenAI chat requests."""
        if self.max_completion_tokens is not None:
            return validate_max_tokens(self.max_completion_tokens)
        if self.max_tokens is not None:
            return validate_max_tokens(self.max_tokens)
        return DEFAULT_MAX_TOKENS

    def get_messages(self) -> list[ChatMessage]:
        """Get messages from either 'messages' or 'prompt' field."""
        if self.messages is not None:
            return self.messages
        elif self.prompt is not None:
            return self.prompt
        else:
            raise ValueError("Either 'messages' or 'prompt' field is required")


class CompletionRequest(BaseModel):
    """Request model for text completions (OpenAI-compatible)."""

    model_config = {"extra": "ignore"}

    model: str | None = None
    # Required when no prompt_token_ids are supplied. Per the OpenAI spec this
    # may also be an array of token ids; that form is accepted and routed to the
    # pre-tokenized path (see get_prompt_or_tokens). The nested
    # array-of-token-arrays (batch) form is not supported.
    prompt: Annotated[str | list[int] | None, _PACK, _UNPACK] = None
    temperature: float | None = DEFAULT_TEMPERATURE
    top_k: int | None = DEFAULT_TOP_K
    top_p: float | None = DEFAULT_TOP_P
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    max_completion_tokens: int | None = None
    stop: list[str] | None = None
    ignore_eos: bool | None = False
    stream: bool | None = False
    # Optional KV-transfer metadata for P/D disaggregation.
    kv_transfer_params: KvTransferParams | None = None
    # Optional DPA routing hint inserted by atomesh for DP-aware workers.
    data_parallel_rank: int | None = None
    n: int | None = 1
    # See `ChatCompletionRequest` for both of these.
    prompt_token_ids: PackedPromptTokenIds | None = None
    return_token_ids: bool | None = None

    def get_prompt_token_ids(self) -> PromptTokenIds | array.array | None:
        """This request's pre-tokenized prompt, or None to tokenize `prompt`."""
        return resolve_prompt_token_ids(self.prompt_token_ids, self.kv_transfer_params)

    def get_prompt_or_tokens(self) -> str | PromptTokenIds | array.array:
        """Return pre-tokenized IDs when supplied, otherwise require text."""
        ids = self.get_prompt_token_ids()
        if ids is not None:
            return ids
        if self.prompt is None:
            raise ValueError("either 'prompt' or 'prompt_token_ids' is required")
        if self.prompt == []:
            raise ValueError("'prompt' was given as a token array but is empty")
        return self.prompt

    def get_max_tokens(self) -> int:
        """Return the effective generation cap for completion requests."""
        if self.max_completion_tokens is not None:
            return validate_max_tokens(self.max_completion_tokens)
        if self.max_tokens is not None:
            return validate_max_tokens(self.max_tokens)
        return DEFAULT_MAX_TOKENS


def _one_or_many(value: Any) -> Any:
    """A single stop string as a list of one."""
    return [value] if isinstance(value, str) else value


# DeepSeek's API takes one stop string or a list of them.
OneOrManyStops = Annotated[list[str] | None, BeforeValidator(_one_or_many)]


class BetaChatCompletionRequest(ChatCompletionRequest):
    """``/beta/chat/completions``: Chat with DeepSeek's beta contract.

    A final assistant message may carry ``prefix: true`` to be continued
    (see ``prefix_completion``), and ``stop`` may be a single string.
    """

    stop: OneOrManyStops = None


class BetaCompletionRequest(CompletionRequest):
    """``/beta/completions``: completions with DeepSeek's FIM parameters.

    ``/v1/completions`` does not declare these, so it ignores them, as it
    always has.
    """

    stop: OneOrManyStops = None
    # Text after the gap that fill-in-the-middle asks the model to fill.
    suffix: str | None = None
    # Only with `stream`: `include_usage` puts `usage` on every chunk.
    stream_options: dict[str, Any] | None = None
    # Return the prompt ahead of the completion; not with `suffix`.
    echo: bool | None = False
    # DeepSeek's range. Completions return no token probabilities yet, so
    # a value is refused rather than dropped.
    logprobs: Annotated[int, Field(strict=True, ge=0, le=20)] | None = None

    def get_max_tokens(self) -> int:
        """As for /v1, except that 0 is allowed: DeepSeek's completions take
        ``max_tokens >= 0``, and 0 generates nothing (the ``echo`` alone).
        """
        limit = (
            self.max_completion_tokens
            if self.max_completion_tokens is not None
            else self.max_tokens
        )
        return 0 if limit == 0 else super().get_max_tokens()


# ============================================================================
# Response Models
# ============================================================================


class ChatCompletionResponse(BaseModel):
    """Response model for chat completions."""

    id: str
    object: str = CHAT_COMPLETION_OBJECT
    created: int
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, Any]
    kv_transfer_params: dict[str, Any] | None = None
    # Echoed back only when the request set `return_token_ids`.
    prompt_token_ids: PromptTokenIds | None = None

    model_config = ConfigDict(extra="allow")


class CompletionResponse(BaseModel):
    """Response model for text completions."""

    id: str
    object: str = TEXT_COMPLETION_OBJECT
    created: int
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, Any]
    # Optional KV-transfer metadata returned for P/D disaggregation.
    kv_transfer_params: dict[str, Any] | None = None
    # Echoed back only when the request set `return_token_ids`.
    prompt_token_ids: PromptTokenIds | None = None


class ModelCard(BaseModel):
    """Model card for /v1/models endpoint."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "atom"
    name: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: list[str] | None = None
    output_modalities: list[str] | None = None
    effort: dict[str, Any] | None = None
    structured_output: dict[str, Any] | None = None


class ModelList(BaseModel):
    """Response for /v1/models endpoint."""

    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """OpenAI-format error response."""

    error: dict[str, Any]
