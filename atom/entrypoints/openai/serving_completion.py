# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Text completion handler for the OpenAI-compatible API."""

import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from .protocol import (
    STREAM_DONE_MESSAGE,
    TEXT_COMPLETION_OBJECT,
    CompletionResponse,
    ServerAborted,
    openai_stop_reason,
    server_aborted_frames,
)
from .sse import data_frame
from .streaming_dispatch import StreamOutputCollector

logger = logging.getLogger("atom")


def create_completion_chunk(
    request_id: str,
    model: str,
    text: str,
    finish_reason: str | None = None,
    usage: dict | None = None,
    index: int = 0,
    include_usage: bool = False,
    **extra_fields: Any,
) -> str:
    """Create a text completion chunk in SSE format.

    ``index`` selects ``choices[0].index``; fan-out siblings share one SSE
    stream and are distinguished by this field.

    ``finish_reason`` belongs on the terminal chunk and nowhere else, already
    translated by `openai_stop_reason`. Both streaming paths here used to pass
    the engine's own word on every *content* chunk while hardcoding `"stop"`
    on the terminal one, so a single response reported `max_tokens` in a place
    clients do not read and `stop` in the place they do.

    ``include_usage`` puts ``usage`` on the chunk even when it is null, as
    ``stream_options.include_usage`` asks of every chunk but the last.
    """
    chunk = {
        "id": request_id,
        "object": TEXT_COMPLETION_OBJECT,
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": index,
                "text": text,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
    }
    chunk.update(extra_fields)
    if usage is not None or include_usage:
        chunk["usage"] = usage
    return data_frame(chunk)


async def stream_completion_response(
    request_id: str,
    model: str,
    stream_collector: StreamOutputCollector,
    seq_id: int,
    num_prompt_tokens: int,
    cleanup_stream,
    cleanup_request,
    echo: str = "",
    include_usage: bool = False,
    usage_on_finish: bool = False,
) -> AsyncGenerator[str, None]:
    """Generate streaming text completion response.

    ``num_prompt_tokens`` is the engine-computed prompt length (``Sequence.
    num_prompt_tokens``); reusing it avoids re-tokenizing the prompt on the
    event loop at stream start.

    ``echo`` leads the first chunk's text. With ``usage_on_finish`` (the
    deployment's choice, as for Chat) the usage rides on the finish chunk
    and no usage-only chunk follows, and ``include_usage`` puts ``usage:
    null`` on every chunk before it. Otherwise a usage-only chunk precedes
    ``[DONE]``, as /v1 always has.
    """
    num_tokens_input = num_prompt_tokens
    num_tokens_output = 0
    num_cached_tokens = 0
    null_usage = usage_on_finish and include_usage

    # Assume abort until the engine's finished chunk arrives. On client
    # disconnect the generator is closed (GeneratorExit) before we get there,
    # so the finally below aborts the still-running seq; on normal completion
    # we flip this to False and skip the (no-op) abort.
    aborted = True
    # The engine's own word, kept for the terminal chunk. It arrives on the
    # chunk that reports `finished`, which is not the frame it belongs on.
    engine_reason: str | None = None
    try:
        while True:
            chunk_data = await stream_collector.get()
            # The echo leads the first chunk rather than going out on its
            # own: every stream waits on its collector before the first
            # frame, which keeps queueing and prefill out of the silence
            # watch (`FrameWait`).
            new_text = echo + chunk_data["text"]
            echo = ""
            num_tokens_output += len(chunk_data.get("token_ids", []))
            num_cached_tokens = chunk_data.get("num_cached_tokens") or num_cached_tokens
            engine_reason = chunk_data.get("finish_reason") or engine_reason

            extra_fields: dict[str, Any] = {}
            if "kv_transfer_params" in chunk_data:
                extra_fields["kv_transfer_params"] = chunk_data["kv_transfer_params"]

            content_chunk = create_completion_chunk(
                request_id,
                model,
                new_text,
                finish_reason=None,  # the terminal chunk carries it
                include_usage=null_usage,
                **extra_fields,
            )

            if chunk_data.get("finished", False):
                aborted = False
                # Coalesce the finalization SSE messages (content + stop + usage
                # + [DONE]) into a single send. At a wave boundary many requests
                # finish simultaneously; collapsing 4 sends/req to 1 cuts the
                # per-request socket-write syscalls that saturate the API loop.
                usage_chunk = {
                    "id": request_id,
                    "object": TEXT_COMPLETION_OBJECT,
                    "created": int(time.time()),
                    "model": model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": num_tokens_input,
                        "completion_tokens": num_tokens_output,
                        "total_tokens": num_tokens_input + num_tokens_output,
                        "prompt_tokens_details": {"cached_tokens": num_cached_tokens},
                    },
                }
                finish = create_completion_chunk(
                    request_id,
                    model,
                    "",
                    openai_stop_reason(engine_reason) or "stop",
                    usage=usage_chunk["usage"] if usage_on_finish else None,
                    include_usage=null_usage,
                )
                if not usage_on_finish:
                    finish += data_frame(usage_chunk)
                yield content_chunk + finish + STREAM_DONE_MESSAGE
                return

            yield content_chunk
    except ServerAborted as exc:
        aborted = False  # the engine ended it: nothing left to abort there
        yield server_aborted_frames(exc)
    finally:
        cleanup_stream(seq_id, aborted=aborted)
        cleanup_request(request_id)


def build_completion_response(
    request_id: str,
    model: str,
    final_output: dict[str, Any],
    echo: str = "",
) -> CompletionResponse:
    """Build a non-streaming text completion response (single choice).

    ``echo`` is the prompt, returned ahead of the completion when asked for.
    """
    response = CompletionResponse(
        id=request_id,
        created=int(time.time()),
        model=model,
        choices=[
            {
                "index": 0,
                "text": echo + final_output["text"],
                "finish_reason": openai_stop_reason(final_output["finish_reason"]),
            }
        ],
        usage={
            "prompt_tokens": final_output["num_tokens_input"],
            "completion_tokens": final_output["num_tokens_output"],
            "total_tokens": final_output["num_tokens_input"]
            + final_output["num_tokens_output"],
            "prompt_tokens_details": {
                "cached_tokens": final_output.get("num_cached_tokens", 0)
            },
            "ttft_s": round(final_output.get("ttft", 0.0), 4),
            "tpot_s": round(final_output.get("tpot", 0.0), 4),
            "latency_s": round(final_output.get("latency", 0.0), 4),
        },
    )
    update: dict[str, Any] = {}
    if "kv_transfer_output_meta_info" in final_output:
        update["kv_transfer_params"] = final_output["kv_transfer_output_meta_info"]
    if "prompt_token_ids" in final_output:
        update["prompt_token_ids"] = final_output["prompt_token_ids"]
    if update:
        response = response.model_copy(update=update)
    return response


def build_completion_response_multi(
    request_id: str,
    model: str,
    final_outputs: list[dict[str, Any]],
    echo: str = "",
) -> CompletionResponse:
    """Build a non-streaming response with one choice per fan-out sibling."""
    assert final_outputs, "build_completion_response_multi requires at least one output"
    choices = [
        {
            "index": i,
            "text": echo + out["text"],
            "finish_reason": openai_stop_reason(out["finish_reason"]),
        }
        for i, out in enumerate(final_outputs)
    ]
    prompt_tokens = final_outputs[0]["num_tokens_input"]
    completion_tokens = sum(out["num_tokens_output"] for out in final_outputs)
    response = CompletionResponse(
        id=request_id,
        created=int(time.time()),
        model=model,
        choices=choices,
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": final_outputs[0].get("num_cached_tokens", 0)
            },
            "ttft_s": round(
                max((out.get("ttft", 0.0) for out in final_outputs), default=0.0), 4
            ),
            "tpot_s": round(
                max((out.get("tpot", 0.0) for out in final_outputs), default=0.0), 4
            ),
            "latency_s": round(
                max((out.get("latency", 0.0) for out in final_outputs), default=0.0), 4
            ),
            "num_choices": len(final_outputs),
        },
    )
    # Sibling outputs share the first output's prompt IDs.
    if "prompt_token_ids" in final_outputs[0]:
        response = response.model_copy(
            update={"prompt_token_ids": final_outputs[0]["prompt_token_ids"]}
        )
    return response


async def stream_completion_response_fanout(
    request_id: str,
    model: str,
    shared_collector: StreamOutputCollector,
    seq_ids: list[int],
    num_prompt_tokens: int,
    cleanup_stream,
    cleanup_request,
    echo: str = "",
    include_usage: bool = False,
    usage_on_finish: bool = False,
) -> AsyncGenerator[str, None]:
    """Streaming variant multiplexing ``len(seq_ids)`` siblings into one SSE.

    Each chunk pulled from ``shared_collector`` is a ``(sibling_index, chunk_data)``
    tuple; we re-emit with ``choices[0].index = sibling_index``. Finishes
    only when every sibling has reported ``finished=True``.

    ``num_prompt_tokens`` is the engine-computed prompt length shared by all
    siblings; reusing it avoids re-tokenizing on the event loop at stream
    start.

    ``echo``, ``include_usage`` and ``usage_on_finish`` are as for
    :func:`stream_completion_response`; each sibling's echo leads its own
    first chunk, and the usage rides on the last sibling's finish chunk.
    """
    n = len(seq_ids)
    num_tokens_input = num_prompt_tokens
    num_tokens_output = [0] * n
    num_cached_tokens = 0
    finished = [False] * n
    engine_reasons: list[str | None] = [None] * n

    # Assume abort until every sibling has reported finished; a client
    # disconnect closes the generator first, leaving this True so the finally
    # aborts whichever siblings are still running.
    aborted = True
    pending_echo = [echo] * n
    null_usage = usage_on_finish and include_usage
    try:
        while not all(finished):
            idx, chunk_data = await shared_collector.get()
            if finished[idx]:
                continue
            new_text = pending_echo[idx] + chunk_data["text"]
            pending_echo[idx] = ""
            num_tokens_output[idx] += len(chunk_data.get("token_ids", []))
            num_cached_tokens = chunk_data.get("num_cached_tokens") or num_cached_tokens
            engine_reasons[idx] = chunk_data.get("finish_reason") or engine_reasons[idx]

            extra_fields: dict[str, Any] = {}
            if "kv_transfer_params" in chunk_data:
                extra_fields["kv_transfer_params"] = chunk_data["kv_transfer_params"]

            yield create_completion_chunk(
                request_id,
                model,
                new_text,
                finish_reason=None,  # the terminal chunk carries it
                index=idx,
                include_usage=null_usage,
                **extra_fields,
            )

            if chunk_data.get("finished", False):
                finished[idx] = True

        aborted = False

        usage = {
            "prompt_tokens": num_tokens_input,
            "completion_tokens": sum(num_tokens_output),
            "total_tokens": num_tokens_input + sum(num_tokens_output),
            "num_choices": n,
            "prompt_tokens_details": {"cached_tokens": num_cached_tokens},
        }
        usage_chunk = {
            "id": request_id,
            "object": TEXT_COMPLETION_OBJECT,
            "created": int(time.time()),
            "model": model,
            "choices": [],
            "usage": usage,
        }
        # Coalesce the per-sibling stop chunks + usage + [DONE] into one send.
        finish = "".join(
            create_completion_chunk(
                request_id,
                model,
                "",
                openai_stop_reason(engine_reasons[i]) or "stop",
                usage=usage if usage_on_finish and i == n - 1 else None,
                index=i,
                include_usage=null_usage,
            )
            for i in range(n)
        )
        if not usage_on_finish:
            finish += data_frame(usage_chunk)
        yield finish + STREAM_DONE_MESSAGE
    except ServerAborted as exc:
        # Still aborted: a sibling the engine had not taken in yet goes on.
        yield server_aborted_frames(exc)
    finally:
        for sid in seq_ids:
            cleanup_stream(sid, aborted=aborted)
        cleanup_request(request_id)
