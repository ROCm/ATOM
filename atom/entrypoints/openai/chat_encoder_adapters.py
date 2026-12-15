# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Model-scoped adapters for dynamically loaded chat encoders."""

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import deepseek_v41_encoder
from .reasoning_controls import ReasoningRules

logger = logging.getLogger("atom")

MessageEncoder = Callable[..., str]
MessagePreparer = Callable[[list[dict], list[dict] | None], list[dict]]
KwargsPreparer = Callable[[dict[str, Any]], dict[str, Any]]


def _identity_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return kwargs


def _inert_form(placeholder: str) -> str:
    """``placeholder`` spelled so no tokenizer reads it as a special token.

    DeepSeek's image placeholder is written with full-width bars; with ASCII
    bars the same characters tokenize as ordinary text. A placeholder with
    nothing to swap gets a zero-width space after its first character.
    """
    inert = placeholder.replace("\uff5c", "|").replace("\u2581", "_")
    if inert == placeholder:
        inert = placeholder[:1] + "\u200b" + placeholder[1:]
    return inert


def _inert_blocks(blocks: Any, placeholder: str, inert: str) -> Any:
    """``blocks`` with the placeholder defused in its text blocks only.

    Image blocks are the one place the placeholder is meant to appear, and the
    encoder writes it there itself, so they are left alone.
    """
    if not isinstance(blocks, list):
        return blocks
    out = []
    for block in blocks:
        if (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            and placeholder in block["text"]
        ):
            block = {**block, "text": block["text"].replace(placeholder, inert)}
        out.append(block)
    return out


def _copy_messages(
    messages: list[dict], _tools: list[dict] | None = None
) -> list[dict]:
    """Return shallow message copies without model-specific rewriting."""
    return [dict(message) for message in messages]


def _prepare_deepseek_v4_messages(
    messages: list[dict], tools: list[dict] | None
) -> list[dict]:
    """Prepare the internal message shape expected by DSV4 ``encode_messages``.

    The DeepSeek-V4 reference encoder reads tool schemas from a system message's
    ``tools`` field. Match vLLM's model-specific tokenizer wrapper by prepending
    a synthetic tool-carrying system message, without reordering or merging the
    caller's existing messages.
    """
    prepared = _copy_messages(messages)
    if tools:
        prepared.insert(0, {"role": "system", "tools": tools})
    return prepared


@dataclass(frozen=True)
class MessageEncoderAdapter:
    """A raw model encoder plus its model-specific message preparation."""

    name: str
    encode: MessageEncoder
    prepare_messages: MessagePreparer
    supports_tools: bool = False
    # The file the encoder was loaded from. `encode` is a closure defined in
    # `chat_encoders`, so `inspect.getmodule(encode)` names *that* module --
    # reading the model's own source needs the path carried here.
    source_path: str = ""
    # What this encoder's signature will accept, or ``None`` when it takes
    # `**kwargs` and so accepts anything. See `__call__`.
    accepts: frozenset[str] | None = field(default=None, compare=False)
    # Values this model's loader wants set when the caller did not. Applied
    # after the filter and subject to it, so a default the encoder cannot take
    # is dropped like any other kwarg rather than raising.
    defaults: dict[str, Any] = field(default_factory=dict, compare=False)
    prepare_kwargs: KwargsPreparer = _identity_kwargs
    preserve_content: bool = False
    # Whether the encoder takes a history tool call's arguments as the JSON
    # string the client sent, not parsed into a mapping.
    preserve_tool_call_arguments: bool = False
    reasoning_rules: ReasoningRules | None = None
    # The encoder module's own message processing, when it has one
    # (DeepSeek-V4.1's `process_image_messages`: joins a content list's text
    # blocks and refuses image placeholder tokens). Text this server places
    # after the render -- an assistant prefix -- goes through it as the
    # rendered messages do.
    process_image_messages: Callable[[list[dict]], tuple[list[dict], list]] | None = (
        field(default=None, compare=False)
    )
    # The literal this encoder reserves for an image slot (DeepSeek-V4.1's
    # `IMAGE_PLACEHOLDER`), or ``None`` for an encoder with no such token.
    # Its `encode_messages` refuses any message whose text contains it, so a
    # tool result, a diff or a quoted file that merely mentions the token
    # failed the whole request with a 400. See `neutralize_image_placeholder`.
    image_placeholder: str | None = field(default=None, compare=False)

    def neutralize_image_placeholder(self, messages: list[dict]) -> list[dict]:
        """``messages`` with the image placeholder defused in their text.

        The encoder's refusal is not noise: tokenized as it stands the literal
        becomes the real image special token, with no image behind it. What a
        message says is not an image, though, so the literal is respelled
        rather than the request refused -- the model reads the same characters
        and the tokenizer reads plain text. Applied to ``content``,
        ``content_blocks`` and ``reasoning_content`` text, in every role;
        image blocks are untouched. Returns ``messages`` itself when this
        encoder reserves no placeholder or no message carries it, and never
        mutates a message it was given.
        """
        placeholder = self.image_placeholder
        if not placeholder:
            return messages
        inert = _inert_form(placeholder)
        out = []
        for message in messages:
            changes = {}
            for key in ("content", "content_blocks"):
                value = message.get(key)
                if isinstance(value, str):
                    if placeholder in value:
                        changes[key] = value.replace(placeholder, inert)
                elif isinstance(value, list):
                    scrubbed = _inert_blocks(value, placeholder, inert)
                    if scrubbed != value:
                        changes[key] = scrubbed
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and placeholder in reasoning:
                changes["reasoning_content"] = reasoning.replace(placeholder, inert)
            out.append({**message, **changes} if changes else message)
        return out

    def __call__(self, messages: list[dict], **kwargs: Any) -> str:
        """Render, passing on only the kwargs this encoder can take.

        A Jinja template silently ignores a kwarg it does not read; a Python
        encoder raises `TypeError`. The request handler forwards template
        controls it cannot know the model reads -- `response_format`,
        `tool_choice`, `thinking_effort`, and whatever a client puts in
        `chat_template_kwargs` -- so a request carrying any of them was a 500
        on every model that ships an encoder instead of a template, which on
        this box is DeepSeek-V4 and Kimi-K3. `tool_choice: "none"` reached it
        that way the moment the Anthropic endpoint began honouring the field.

        Dropped rather than raised, so the two rendering paths behave the same
        way: unread means unread. Logged at debug, because a kwarg a model
        cannot take is worth seeing when a template control appears not to
        work.
        """
        for name, value in self.defaults.items():
            kwargs.setdefault(name, value)
        kwargs = self.prepare_kwargs(kwargs)
        if self.accepts is not None:
            unread = [name for name in kwargs if name not in self.accepts]
            for name in unread:
                logger.debug(
                    "chat encoder %s does not take %r; ignoring it", self.name, name
                )
                kwargs.pop(name)
        return self.encode(messages, **kwargs)


@dataclass(frozen=True)
class _EncoderPreparation:
    messages: MessagePreparer = _copy_messages
    kwargs: KwargsPreparer = _identity_kwargs
    supports_tools: bool = False
    preserve_content: bool = False
    preserve_tool_call_arguments: bool = False
    reasoning_rules: ReasoningRules | None = None


_PREPARERS = {
    # DeepSeek-V3.2's and V4's encoders read a history tool call's arguments
    # as the JSON string the client sent: V3.2's `json.loads` it (a mapping
    # raises), V4's renders a mapping as one `arguments` parameter.
    "encoding_dsv32": _EncoderPreparation(preserve_tool_call_arguments=True),
    "encoding_dsv4": _EncoderPreparation(
        messages=_prepare_deepseek_v4_messages,
        supports_tools=True,
        preserve_tool_call_arguments=True,
    ),
    "encoding_dsv41": _EncoderPreparation(
        messages=deepseek_v41_encoder.prepare_messages,
        kwargs=deepseek_v41_encoder.prepare_kwargs,
        supports_tools=True,
        preserve_content=True,
        reasoning_rules=deepseek_v41_encoder.REASONING_RULES,
    ),
}

# A generic filename does not identify a protocol. Only the checkpoint's
# explicit model_type selects the V4.1 hooks.
_MODEL_ENCODERS = {"deepseek_v41": "encoding_dsv41"}


def _accepted_kwargs(encoder: MessageEncoder) -> frozenset[str] | None:
    """The keyword names ``encoder`` takes, or ``None`` for "anything".

    ``None`` also when the signature cannot be read at all -- a C callable, a
    functools wrapper without `__wrapped__`. Passing everything through is
    what happened before this existed, so an unreadable signature is no worse
    than it was, and refusing to load the encoder over it would be.
    """
    try:
        params = inspect.signature(encoder).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return frozenset(
        name
        for name, p in params.items()
        if p.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


def build_message_encoder_adapter(
    module_name: str,
    encoder: MessageEncoder,
    source_path: str = "",
    accepts_from: MessageEncoder | None = None,
    defaults: dict[str, Any] | None = None,
    model_type: str | None = None,
    process_image_messages: Callable | None = None,
    image_placeholder: str | None = None,
) -> MessageEncoderAdapter:
    """Build an adapter registered for ``module_name`` or an identity adapter.

    ``accepts_from`` is the callable whose signature says what may be passed,
    when that is not ``encoder`` itself. The loader wraps the model's function
    in a closure taking ``**kwargs``, and reading the *wrapper* would answer
    "anything" for every encoder there is.
    """
    if module_name == "encoding":
        module_name = _MODEL_ENCODERS.get(model_type, module_name)
    preparation = _PREPARERS.get(module_name, _EncoderPreparation())
    return MessageEncoderAdapter(
        name=module_name,
        encode=encoder,
        prepare_messages=preparation.messages,
        prepare_kwargs=preparation.kwargs,
        supports_tools=preparation.supports_tools,
        preserve_content=preparation.preserve_content,
        preserve_tool_call_arguments=preparation.preserve_tool_call_arguments,
        reasoning_rules=preparation.reasoning_rules,
        source_path=source_path,
        accepts=_accepted_kwargs(accepts_from or encoder),
        defaults=dict(defaults or {}),
        process_image_messages=process_image_messages,
        image_placeholder=image_placeholder or None,
    )
