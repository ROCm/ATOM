# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Chat-template dispatch for the OpenAI chat endpoint.

Some models (e.g. DeepSeek V4) ship a Python encoder under ``<model>/encoding/``
instead of a Jinja ``chat_template``. This module discovers such encoders at
server startup and provides :func:`apply_chat_template`, a single entry point
that the request handler calls — it transparently routes to the custom encoder
when one was found, or to ``tokenizer.apply_chat_template`` otherwise.
"""

import importlib.util
import json
import logging
import os
import pathlib
from typing import Any

from jinja2 import TemplateError

from atom.model_loader.weight_utils import local_model_dir

from .chat_encoder_adapters import (
    MessageEncoderAdapter,
    build_message_encoder_adapter,
)
from .protocol import ChatMessage

logger = logging.getLogger("atom")


def _load_encoder_from_dir(model_path: str) -> MessageEncoderAdapter | None:
    """Look for ``<model>/encoding/encoding_*.py`` and load ``encode_messages``.

    Returns ``None`` when the directory or matching file is absent (model uses
    the standard Jinja path). Returns ``None`` and warns on ambiguity (multiple
    matches) or load failures. Raises `OSError` where the directory is there
    and cannot be listed: a failed listing is not a model without an encoder,
    and taking it for one renders every prompt with the Jinja template. So
    does a ``config.json`` that is there and cannot be read, for the generic
    ``encoding.py``, whose preparation the model type picks.

    """
    enc_dir = os.path.join(model_path, "encoding")
    if not os.path.isdir(enc_dir):
        return None

    # Not a glob, which answers a listing that failed with no file.
    with os.scandir(enc_dir) as entries:
        candidates = sorted(
            entry.path
            for entry in entries
            if entry.name.startswith("encoding_") and entry.name.endswith(".py")
        )
    standalone = os.path.join(enc_dir, "encoding.py")
    if os.path.isfile(standalone):
        candidates.append(standalone)
    if not candidates:
        return None
    if len(candidates) > 1:
        logger.warning(
            f"Multiple message encoders found in {enc_dir}, refusing to guess: "
            f"{[os.path.basename(p) for p in candidates]}"
        )
        return None

    enc_path = candidates[0]
    module_name = os.path.splitext(os.path.basename(enc_path))[0]
    try:
        spec = importlib.util.spec_from_file_location(module_name, enc_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        raw = mod.encode_messages
    except Exception:
        # Broad on purpose: this executes a file the operator supplied, so the
        # failure can be anything that module raises, and a bad encoder must
        # not stop the server. `exc_info` rather than `{e}` -- the message
        # alone was never enough to debug someone else's encoder, and the
        # traceback names the line inside it.
        logger.warning(f"Failed to load encoder from {enc_path}", exc_info=True)
        return None

    model_type = None
    if module_name == "encoding":
        try:
            with open(os.path.join(model_path, "config.json")) as config_file:
                model_type = json.load(config_file).get("model_type")
        # No ``config.json``, or one that is not a JSON object: the default
        # preparation. One that is there and fails to read (an I/O error on a
        # network mount) is not a model without a type: the server would
        # prepare every request without the model's own rules, so that
        # `OSError` is the caller's.
        except (FileNotFoundError, ValueError, AttributeError):
            logger.debug("No model_type for encoder %s", enc_path, exc_info=True)

    logger.info(f"Loaded message encoder from {enc_path}")
    # Its own message processing, for text placed after the render (an
    # assistant prefix); see `MessageEncoderAdapter.process_image_messages`.
    process = getattr(mod, "process_image_messages", None)
    # The token the encoder reserves for an image slot and refuses in text.
    placeholder = getattr(mod, "IMAGE_PLACEHOLDER", None)
    # Handed to the adapter rather than applied in a wrapper here. A wrapper
    # runs *after* the adapter has filtered kwargs against the encoder's
    # signature, so the one kwarg it adds is the one the filter cannot remove:
    # an encoder that does not take `thinking_mode` raised `TypeError` on
    # every real request while the startup probe -- which now counts TypeError
    # as a refusal -- reported only "tool calls will be delivered as plain
    # text". Silent at startup, 500 on every chat.
    return build_message_encoder_adapter(
        module_name,
        raw,
        enc_path,
        defaults={"thinking_mode": "thinking"},
        model_type=model_type,
        process_image_messages=process if callable(process) else None,
        image_placeholder=placeholder if isinstance(placeholder, str) else None,
    )


def load_custom_message_encoder(model_path: str) -> MessageEncoderAdapter | None:
    """Probe ``model_path`` once at startup for a custom message encoder.

    Returns the encoder, or ``None`` when the model uses the standard Jinja
    ``chat_template`` path. Result should be cached by the caller — this does
    filesystem IO and a Python import.
    """
    return _load_encoder_from_dir(local_model_dir(model_path))


# The smallest request that makes a template show its framing. Nothing is
# ever sent to the model; only what the template wraps a turn in matters.
PROBE_MESSAGES: list[dict] = [{"role": "user", "content": "hi"}]
PROBE_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather in a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def chat_template_source(
    tokenizer: Any, custom_encoder: MessageEncoderAdapter | None = None
) -> str:
    """The model's chat template as text to search, or ``""`` if it ships none.

    Deliberately not a rendered prompt, and the two are not interchangeable:
    a marker that appears only in the template's own logic is absent from a
    fresh prompt. Measured on this box -- Qwen3.5's source carries `<think>`
    and `</think>`, its rendered prompt carries only `<think>`, and
    Qwen3-8B's rendered prompt carries neither. A question about what the
    template *does with a reply* has to read the source; a question about what
    the prompt *tells the model* has to read the render
    (:func:`render_probe_prompt`).

    Two shapes bite anyone reaching for the raw attribute, which is why this
    exists rather than `getattr(tokenizer, "chat_template", "")`:
    multi-template tokenizers hold a ``dict``, and `"</think>" in <dict>`
    silently tests the *keys*; and it is ``None`` for every model that ships a
    Python encoder instead of Jinja (Kimi-K3, DeepSeek-V4), whose literals
    live in that module's source instead.
    """
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        return template
    if isinstance(template, dict):
        # Every named variant, so a marker in any of them counts. Searching
        # the dict itself would have searched the names.
        return "\n".join(str(v) for v in template.values())
    if custom_encoder is not None and custom_encoder.source_path:
        try:
            return pathlib.Path(custom_encoder.source_path).read_text()
        except OSError as e:
            logger.warning("Could not read %s: %s", custom_encoder.source_path, e)
    return ""


# (kwarg, off-value, on-value) triples, tried in order. Every family on this
# box is covered: Qwen reads `enable_thinking`, Kimi-K3 `thinking`, and
# `thinking_mode` is read by two families with disjoint vocabularies --
# MiniMax-M3 wants "disabled"/"enabled" and DeepSeek-V4's encoder asserts on
# anything outside {"chat", "thinking"}. Hence pairs of the same name, and
# hence the order: "disabled" first, so MiniMax matches before V4's rejection
# of it sends the probe on to "chat".
#
# The on-value is the off-value's counterpart and is not probed for. It cannot
# be: most templates default to reasoning on, so passing their on-value renders
# identically to passing nothing, and "the render changed" -- the evidence the
# off-probe runs on -- is absent by construction. Only MiniMax, whose default
# is off, differs when switched on.
REASONING_TOGGLES: tuple[tuple[str, Any, Any], ...] = (
    ("enable_thinking", False, True),
    ("thinking", False, True),
    ("thinking_mode", "disabled", "enabled"),
    ("thinking_mode", "chat", "thinking"),
)

# A template refusing a probe value, by name. A model-shipped Python encoder
# validates with a bare `assert`; Jinja raises its own; a signature that does
# not take the kwarg raises TypeError. Refusal means "not this pair, try the
# next" -- anything else is a bug and is left to propagate.
_PROBE_REFUSALS = (TemplateError, TypeError, ValueError, AssertionError)


_MID_SYSTEM_TOP = "MID_SYSTEM_PROBE_TOP"
_MID_SYSTEM_USER = "MID_SYSTEM_PROBE_USER"
_MID_SYSTEM_PRIOR = "MID_SYSTEM_PROBE_PRIOR"
_MID_SYSTEM_LAST = "MID_SYSTEM_PROBE_LAST"
_MID_SYSTEM_MARK = "MID_SYSTEM_PROBE_MARK"


def template_takes_mid_system(
    tokenizer: Any, custom_encoder: MessageEncoderAdapter | None = None
) -> bool:
    """Whether the template renders a system message inside the conversation
    where it was sent, without disturbing the turns around it.

    Claude Code sends reminders that way, typically right after a user turn
    and before the assistant's reply. Of the templates on this box,
    DeepSeek-R1's moves them to the head of the prompt (a new prefix every
    turn), gpt-oss's drops them, and DeepSeek-V4's encoder renders one after a
    user turn with no role markers at all, merging that user turn, the
    reminder and the assistant's reply into one run of text; DeepSeek-V4.1,
    GLM-5.2 and Qwen3 take them. A ``False`` only means /v1/messages moves the
    messages into user turns, so any failure here answers ``False``.
    """
    top = {"role": "system", "content": _MID_SYSTEM_TOP}
    user = {"role": "user", "content": _MID_SYSTEM_USER}
    prior = {"role": "assistant", "content": _MID_SYSTEM_PRIOR}
    last = {"role": "user", "content": _MID_SYSTEM_LAST}
    mark = {"role": "system", "content": _MID_SYSTEM_MARK}

    def render(messages):
        return apply_chat_template(tokenizer, custom_encoder, messages)

    try:
        plain = render([top, user, prior, last])
        after_user = render([top, user, mark, prior, last])
        after_assistant = render([top, user, prior, mark, last])
        trailing = render([top, user, prior, last, mark])
    except (*_PROBE_REFUSALS, NotImplementedError):
        # DeepSeek-V4's encoder refuses shapes it does not know this way.
        return False
    except Exception:  # answering False only folds more
        logger.warning(
            "The chat template failed on a system message inside the "
            "conversation; treating it as not taking one.",
            exc_info=True,
        )
        return False

    def in_order(text, *markers):
        positions = [text.find(m) for m in markers]
        return all(p >= 0 for p in positions) and positions == sorted(positions)

    # The assistant turn's header: what the plain render puts between the user
    # turn and the reply. It must still precede the reply after a reminder.
    header = plain[
        plain.find(_MID_SYSTEM_USER)
        + len(_MID_SYSTEM_USER) : plain.find(_MID_SYSTEM_PRIOR)
    ]
    reply_at = after_user.find(_MID_SYSTEM_PRIOR)
    # What the template appends to ask for the answer; a trailing reminder
    # must keep it (the reminder text cannot be part of it).
    generation_prompt = plain[plain.rfind(_MID_SYSTEM_LAST) + len(_MID_SYSTEM_LAST) :]
    return (
        in_order(
            after_user,
            _MID_SYSTEM_USER,
            _MID_SYSTEM_MARK,
            _MID_SYSTEM_PRIOR,
            _MID_SYSTEM_LAST,
        )
        and after_user[:reply_at].endswith(header)
        and in_order(
            after_assistant, _MID_SYSTEM_PRIOR, _MID_SYSTEM_MARK, _MID_SYSTEM_LAST
        )
        and in_order(trailing, _MID_SYSTEM_LAST, _MID_SYSTEM_MARK)
        and trailing.endswith(generation_prompt)
    )


def resolve_reasoning_toggle(
    tokenizer: Any, custom_encoder: MessageEncoderAdapter | None = None
) -> tuple[str, Any, Any] | None:
    """The kwarg that turns this model's reasoning off, and the value, or None.

    Rendered twice and compared, rather than matched against a table of model
    families: a Jinja template silently ignores a kwarg it does not read, so
    "the prompt changed" *is* the evidence that it read this one. That silence
    is also why the question has to be asked at all -- the chat path passed a
    hardcoded ``thinking=`` to every model, which is correct for Kimi-K3 and a
    no-op for the entire Qwen family, whose templates read `enable_thinking`.
    A no-op here is invisible: the model reasons anyway and the client that
    asked for no reasoning simply pays for it.

    ``None`` means the template offers no switch, and for a model that begins
    inside the reasoning channel that means reasoning cannot be turned off at
    all -- worth saying out loud at startup, because the request can then only
    be honoured as far as separating the reasoning and reporting it, never by
    discarding it. On this box only gpt-oss and DeepSeek-R1 answer ``None``,
    and neither opens a channel this way to begin with.

    Verified against every model on this box: Qwen3/Qwen3.5 `enable_thinking`,
    Kimi-K3 `thinking`, MiniMax-M3 `thinking_mode="disabled"`, DeepSeek-V4
    `thinking_mode="chat"` -- and for all six that start inside the channel,
    applying the pair takes the rendered prompt back out of it.
    """
    baseline = render_probe_prompt(tokenizer, custom_encoder, tools=False)
    if baseline is None:
        return None
    for name, off_value, on_value in REASONING_TOGGLES:
        try:
            rendered = apply_chat_template(
                tokenizer, custom_encoder, PROBE_MESSAGES, **{name: off_value}
            )
        except _PROBE_REFUSALS:
            continue
        if rendered != baseline:
            return name, off_value, on_value
    return None


def render_probe_prompt(
    tokenizer: Any,
    custom_encoder: MessageEncoderAdapter | None,
    *,
    tools: bool,
) -> str | None:
    """Render a throwaway turn, to ask the template about itself at startup.

    What a template renders *into the prompt* is the model's own instructions
    -- notably how to call a tool -- so a question about those is asked here
    and not of the template source. The reverse question reads the source
    instead; see :func:`chat_template_source` for why one is not a cheaper
    version of the other.

    ``None`` means the template refused the probe, which is a real answer: a
    template may reject the synthetic tools payload, and a model that does not
    do tool calls should still start. Refusal is `_PROBE_REFUSALS`, the same
    list the reasoning probe uses -- these two ask the same template the same
    kind of question and disagreeing about what counts as a refusal is how a
    model with no chat template at all stopped booting. `transformers` raises
    `ValueError` for that, this caught only `TemplateError` and `TypeError`,
    and both probes run *before* the engine is created, so a base checkpoint
    that used to serve `/v1/completions` perfectly well now died at startup.

    Nothing outside that list is caught -- an unexpected failure here is a
    bug, and a bug that silently turns into "this model has no tool-call
    format" is the class of silence this path exists to end.
    """
    try:
        return apply_chat_template(
            tokenizer,
            custom_encoder,
            PROBE_MESSAGES,
            tools=PROBE_TOOLS if tools else None,
        )
    except _PROBE_REFUSALS as e:
        logger.warning("The model's chat template refused the probe: %s", e)
        return None


_RESULT_FIRST = "TOOL_RESULT_PROBE_FIRST"
_RESULT_SECOND = "TOOL_RESULT_PROBE_SECOND"


def template_sorts_tool_results(
    tokenizer: Any,
    custom_encoder: MessageEncoderAdapter | None = None,
    *,
    argument_strings: bool = False,
) -> bool:
    """Whether the template puts a turn's tool results into the order of its
    calls, whatever order they were sent in.

    Images are bound in message order, so on such a template (Kimi-K3's and
    DeepSeek-V4.1's encoders) results that carry images and come out of call
    order would each be rendered with another's image unless put in order
    first. Any failure answers ``False``: results stay as sent.
    """
    arguments = '{"city": "Paris"}' if argument_strings else {"city": "Paris"}
    calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "get_weather", "arguments": arguments},
        }
        for i in (0, 1)
    ]
    messages = [
        *PROBE_MESSAGES,
        {"role": "assistant", "content": "", "tool_calls": calls},
        *(
            {
                "role": "tool",
                "tool_call_id": call,
                "name": "get_weather",
                "content": text,
            }
            for call, text in (("call_1", _RESULT_SECOND), ("call_0", _RESULT_FIRST))
        ),
    ]
    try:
        text = apply_chat_template(
            tokenizer, custom_encoder, messages, tools=PROBE_TOOLS
        )
    except (*_PROBE_REFUSALS, NotImplementedError):
        return False  # a template without tool turns has no order to keep
    except Exception:  # answering False leaves results as sent
        logger.warning(
            "The chat template failed on a tool-result order probe; imaged tool "
            "results stay as sent.",
            exc_info=True,
        )
        return False
    first, second = text.find(_RESULT_FIRST), text.find(_RESULT_SECOND)
    return 0 <= first < second


def template_needs_tool_call_argument_strings(
    tokenizer: Any, custom_encoder: MessageEncoderAdapter | None
) -> bool:
    """Whether the template refuses history tool-call arguments as a mapping
    but renders them as the JSON string the client sent.

    Arguments are parsed into a mapping by default because most templates
    iterate them; DeepSeek-R1/V3's concatenates them as a string and raises
    ``TypeError`` on a mapping, failing every turn after a tool call, and
    DeepSeek-V3.2's / V4's encoders read the string too.
    """
    # Custom encoders are model-scoped Python, not Jinja: their adapter says
    # (DeepSeek-V3.2's and V4's take the string, V4.1's either form).
    if custom_encoder is not None:
        return custom_encoder.preserve_tool_call_arguments

    def renders(arguments: Any) -> bool:
        call = {"name": "get_weather", "arguments": arguments}
        messages = [
            *PROBE_MESSAGES,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_0", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
        ]
        try:
            apply_chat_template(tokenizer, None, messages, tools=PROBE_TOOLS)
        except _PROBE_REFUSALS:
            return False
        return True

    return not renders({"city": "Paris"}) and renders('{"city": "Paris"}')


def apply_chat_template(
    tokenizer: Any,
    custom_encoder: MessageEncoderAdapter | None,
    messages: list[dict] | list[ChatMessage],
    *,
    tools: list[dict] | None = None,
    preserve_tool_call_arguments: bool = False,
    **kwargs: Any,
) -> str:
    """Render ``messages`` to a prompt string.

    Dispatches to ``custom_encoder`` if one was discovered for this model,
    otherwise to ``tokenizer.apply_chat_template``. Jinja-only kwargs
    (``tokenize``, ``add_generation_prompt``) are stripped on the custom path.
    Model-scoped adapters prepare tools for custom encoders that support them;
    the generic path does not apply DeepSeek-V4-specific message rewriting.
    """
    if messages and isinstance(messages[0], ChatMessage):
        preserve_content = (
            custom_encoder is not None and custom_encoder.preserve_content
        )
        messages = [
            message.to_template_dict(
                preserve_content=preserve_content,
                preserve_tool_call_arguments=preserve_tool_call_arguments,
            )
            for message in messages
        ]
    if custom_encoder is not None:
        for k in ("tokenize", "add_generation_prompt"):
            kwargs.pop(k, None)
        if tools and not custom_encoder.supports_tools:
            logger.warning(
                "tools= is not supported by custom message encoder %s; ignoring.",
                custom_encoder.name,
            )
        messages = custom_encoder.prepare_messages(messages, tools)
        # After preparation, so it sees the shape the encoder will validate.
        messages = custom_encoder.neutralize_image_placeholder(messages)
        return custom_encoder(messages, **kwargs)

    kwargs["tokenize"] = False
    kwargs["add_generation_prompt"] = True
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)
