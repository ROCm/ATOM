# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A small chat client that never follows redirects or saves message bodies."""

import asyncio
import hashlib
import http.client
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit

# Pier builds its own Chat from serializable options inside the trial.
# Share the run's pool with those tasks without changing the loop default.
_http_pool = ContextVar("paired_http_pool", default=None)


@contextmanager
def http_workers(count):
    with ThreadPoolExecutor(
        max_workers=count, thread_name_prefix="paired-http"
    ) as pool:
        token = _http_pool.set(pool)
        try:
            yield
        finally:
            _http_pool.reset(token)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _single_choice(choices, *, stream=False):
    # Usage and heartbeat frames may have no choice. A second entry in
    # one frame is never a continuation of the first, even at the same index.
    if stream and choices == []:
        return None
    if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
        index = choices[0].get("index", 0)
        if type(index) is int and index == 0:
            return choices[0]
    raise ValueError(
        "unexpected streamed choice" if stream else "unexpected chat choice"
    )


def _stream(response, pending):
    """Collect visible text only. Ignore separate reasoning deltas."""
    text, finish, usage = [], None, None
    for line in response:
        # Heartbeats can keep the socket readable while scoring elsewhere
        # delays the event loop's timeout callback.
        pending.check_active()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if not finish or not usage:
                break
            return {
                "choices": [
                    {"message": {"content": "".join(text)}, "finish_reason": finish}
                ],
                "usage": usage,
            }
        chunk = json.loads(data)
        if "error" in chunk:
            raise ValueError("stream error")
        choice = _single_choice(chunk.get("choices", []), stream=True)
        if choice is not None:
            if finish:
                raise ValueError("unexpected streamed choice")
            delta = choice["delta"]
            if delta.get("tool_calls"):
                raise ValueError("unexpected tool calls")
            text.append(delta.get("content") or "")
            finish = choice.get("finish_reason")
        # Earlier usage frames can be progress snapshots. Only the terminal
        # choice or a later usage-only frame can report the final counts.
        if finish and chunk.get("usage") is not None:
            usage = chunk["usage"]
    raise ValueError("incomplete stream")


class _PendingRequest:
    def __init__(self, timeout):
        self.deadline = monotonic() + timeout
        self.cancelled = threading.Event()
        self.sock = None

    def check_active(self):
        if self.cancelled.is_set():
            raise asyncio.CancelledError
        if monotonic() >= self.deadline:
            raise TimeoutError("chat request deadline exceeded")

    def cancel(self):
        self.cancelled.set()
        if self.sock is not None:
            with suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)


def post(url, body, timeout, pending):
    endpoint = urlsplit(url)
    if (
        endpoint.scheme not in ("http", "https")
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("expected an HTTP(S) API base without credentials")
    cls = (
        http.client.HTTPSConnection
        if endpoint.scheme == "https"
        else http.client.HTTPConnection
    )
    # urlsplit removes IPv6 brackets. An implicit port would make http.client
    # parse the last address component as a port.
    port = endpoint.port if endpoint.port is not None else cls.default_port
    connection = cls(endpoint.hostname, port, timeout=timeout)
    try:
        pending.check_active()
        connection.connect()
        # Keep the socket even if getresponse() detaches it from the connection.
        pending.sock = connection.sock
        pending.check_active()
        connection.request(
            "POST",
            endpoint.path.rstrip("/") + "/chat/completions",
            json.dumps(body, allow_nan=False),
            {"Content-Type": "application/json"},
        )
        # With Connection: close, getresponse() transfers ownership of the
        # socket to the response. Release it even if parsing stops early.
        with closing(connection.getresponse()) as response:
            if response.status != 200:
                raise RuntimeError(f"chat HTTP status {response.status}")
            result = (
                _stream(response, pending)
                if body.get("stream")
                else json.load(response)
            )
            # The event loop may be busy scoring another task when the
            # deadline passes. Check completion here, in the HTTP worker.
            pending.check_active()
            return result
    finally:
        connection.close()


@dataclass
class Reply:
    message: dict
    finish: str
    prompt: int
    completion: int
    identity: dict


class Chat:
    def __init__(self, url, model, options, timeout):
        self.url, self.model, self.options, self.timeout = url, model, options, timeout
        self.first_request = None

    async def __call__(self, messages, tools=None):
        body = dict(self.options, messages=messages)
        if tools:
            body["tools"] = tools
        # The served alias is endpoint-specific. The token cap is checked in
        # the run plan separately so a replay can change only that field.
        identity = {
            "request": digest({k: v for k, v in body.items() if k != "max_tokens"})
        }
        if self.first_request is None:
            self.first_request = identity["request"]
        pending = _PendingRequest(self.timeout)
        worker = asyncio.get_running_loop().run_in_executor(
            _http_pool.get(),
            post,
            self.url,
            dict(body, model=self.model),
            self.timeout,
            pending,
        )
        try:
            # A socket timeout alone resets on every read, including SSE
            # heartbeats. wait leaves the thread joinable on expiry or cancellation.
            await asyncio.wait([worker], timeout=pending.deadline - monotonic())
            if not worker.done():
                raise TimeoutError("chat request deadline exceeded")
            result = worker.result()
        except (asyncio.CancelledError, TimeoutError):
            # Interrupt any active read, then join before freeing this slot.
            pending.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        finally:
            # On failure the future owns a traceback back to this frame.
            del worker
        choice = _single_choice(result.get("choices"))
        usage = result["usage"]
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        if (
            type(prompt) is not int
            or prompt < 1
            or type(completion) is not int
            or completion < 0
        ):
            raise ValueError("missing or invalid token counts")
        identity["prompt_tokens"] = prompt
        if body.get("return_token_ids"):
            ids = result.get("prompt_token_ids")
            if (
                not isinstance(ids, list)
                or len(ids) != prompt
                or any(type(i) is not int or i < 0 for i in ids)
            ):
                raise ValueError("invalid prompt token echo")
            identity["tokens"] = digest(ids)
        finish = choice["finish_reason"]
        if finish not in ("length", "stop", "tool_calls"):
            raise ValueError("unexpected finish reason")
        return Reply(choice["message"], finish, prompt, completion, identity)
