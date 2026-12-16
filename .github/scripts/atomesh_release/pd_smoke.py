#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Routes prefill/decode requests through the installed `atomesh`.

The wheel's executable is run the way a recipe runs it, as a vLLM P/D router,
against mock servers on the loopback: two prefill ranks, each with a
bootstrap server, and one decode server. What is checked is that the packaged
executable serves in this environment, not how well it routes (the crate's
tests do that): it becomes ready, every request is answered through a prefill
leg and then a decode leg that carries that prefill's transfer, a session
keeps its prefill rank, a stream is a stream, and the router logs no error.

Standard library only, so it runs in any image the wheel is installed in.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
BASE = int(os.environ.get("ATOMESH_SMOKE_PORT", "47000"))
ROUTER, PROMETHEUS, DECODE = BASE, BASE + 100, BASE + 200
PREFILL = [BASE + 300, BASE + 301]
BOOTSTRAP = [BASE + 310, BASE + 311]
SESSIONS, TURNS = 4, 2

legs: list[dict] = []
legs_lock = threading.Lock()


def server(role: str, rank: int, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if role == "bootstrap" and self.path.startswith("/query"):
                self.reply(200, {"0": {"engine_id": f"engine-{rank}"}})
            elif self.path.startswith("/v1/models"):
                self.reply(
                    200, {"object": "list", "data": [{"id": "m", "object": "model"}]}
                )
            elif self.path.startswith("/health"):
                self.reply(200, {})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            with legs_lock:
                legs.append(
                    {
                        "role": role,
                        "rank": rank,
                        "session": self.headers.get("X-Session-ID"),
                        "transfer": body.get("kv_transfer_params"),
                        "stream": bool(body.get("stream")),
                    }
                )
            if not body.get("stream"):
                self.reply(
                    200,
                    {
                        "id": "c",
                        "object": "chat.completion",
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "hi"},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 1,
                            "total_tokens": 4,
                        },
                        "kv_transfer_params": None,
                    },
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            events = [
                json.dumps(
                    {
                        "id": "c",
                        "object": "chat.completion.chunk",
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": text},
                                "finish_reason": "length" if text == "!" else None,
                            }
                        ],
                    }
                )
                for text in ("h", "i", "!")
            ]
            for event in [*events, "[DONE]"]:
                chunk = f"data: {event}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.write(b"0\r\n\r\n")

    httpd = ThreadingHTTPServer((HOST, port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


def get(path: str) -> dict:
    with urllib.request.urlopen(f"http://{HOST}:{ROUTER}{path}", timeout=5) as reply:
        return json.loads(reply.read())


def chat(session: str, stream: bool) -> tuple[int, str, str]:
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": f"hello {session}"}],
        "max_tokens": 8,
        "stream": stream,
    }
    request = urllib.request.Request(
        f"http://{HOST}:{ROUTER}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-Session-ID": session},
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        return (
            reply.status,
            reply.headers.get("Content-Type", ""),
            reply.read().decode(),
        )


def main() -> int:
    for rank, (prefill, bootstrap) in enumerate(zip(PREFILL, BOOTSTRAP)):
        server("prefill", rank, prefill)
        server("bootstrap", rank, bootstrap)
    server("decode", 0, DECODE)

    command = ["atomesh", "launch", "--host", HOST, "--port", str(ROUTER)]
    command += ["--prometheus-host", HOST, "--prometheus-port", str(PROMETHEUS)]
    command += ["--pd-disaggregation", "--backend", "vllm"]
    for prefill, bootstrap in zip(PREFILL, BOOTSTRAP):
        command += ["--prefill", f"http://{HOST}:{prefill}", str(bootstrap)]
    command += ["--decode", f"http://{HOST}:{DECODE}"]
    command += ["--prefill-policy", "dp_sticky", "--decode-policy", "dp_sticky"]
    command += ["--disable-circuit-breaker", "--request-timeout-secs", "60"]
    command += ["--health-check-timeout-secs", "30", "--queue-size", "1024"]
    command += ["--worker-startup-timeout-secs", "60", "--log-level", "info"]

    failures: list[str] = []
    with tempfile.TemporaryFile() as log:
        router = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            readiness: dict = {}
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and router.poll() is None:
                try:
                    readiness = get("/readiness")
                    if readiness.get("status") == "ready":
                        break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                time.sleep(0.5)
            workers = len(PREFILL) + 1
            if (
                readiness.get("status") != "ready"
                or readiness.get("healthy_workers") != workers
            ):
                failures.append(f"not ready with {workers} workers: {readiness}")
            else:
                for turn in range(TURNS):
                    for index in range(SESSIONS):
                        status, _, text = chat(f"session-{index}", stream=False)
                        content = json.loads(text)["choices"][0]["message"]["content"]
                        if (status, content) != (200, "hi"):
                            failures.append(
                                f"turn {turn} of session-{index}: {status} {text[:200]}"
                            )
                status, content_type, text = chat("stream-0", stream=True)
                if (
                    status != 200
                    or "text/event-stream" not in content_type
                    or "[DONE]" not in text
                ):
                    failures.append(f"stream: {status} {content_type} {text[:200]}")
        finally:
            router.terminate()
            try:
                router.wait(timeout=20)
            except subprocess.TimeoutExpired:
                router.kill()
            log.seek(0)
            router_log = log.read().decode(errors="replace")

    prefills = [leg for leg in legs if leg["role"] == "prefill"]
    decodes = [leg for leg in legs if leg["role"] == "decode"]
    expected = SESSIONS * TURNS + 1
    if not failures and (len(prefills), len(decodes)) != (expected, expected):
        failures.append(
            f"{len(prefills)} prefill and {len(decodes)} decode legs, not {expected} each"
        )
    by_transfer = {(leg["transfer"] or {}).get("transfer_id"): leg for leg in prefills}
    for leg in decodes:
        transfer = leg["transfer"] or {}
        prefill = by_transfer.get(transfer.get("transfer_id"))
        if prefill is None or prefill["session"] != leg["session"]:
            failures.append(
                f"a decode leg of {leg['session']} carries no prefill's transfer: {transfer}"
            )
        elif (
            transfer.get("remote_bootstrap_addr")
            != f"http://{HOST}:{BOOTSTRAP[prefill['rank']]}"
            or transfer.get("remote_engine_id") != f"engine-{prefill['rank']}"
        ):
            failures.append(
                f"a decode leg of {leg['session']} names another rank than its prefill's: {transfer}"
            )
    ranks: dict[str, set[int]] = {}
    for leg in prefills:
        ranks.setdefault(leg["session"], set()).add(leg["rank"])
    for session, on in sorted(ranks.items()):
        if len(on) > 1:
            failures.append(f"{session} moved between prefill ranks {sorted(on)}")
    errors = [line for line in router_log.splitlines() if " ERROR " in line]
    failures.extend(f"router log: {line[:300]}" for line in errors[:5])

    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(
            "--- router log (tail) ---\n" + "\n".join(router_log.splitlines()[-40:]),
            file=sys.stderr,
        )
        return 1
    print(
        f"pd smoke ok: {readiness}; {len(prefills)} prefill and {len(decodes)} decode legs, "
        f"each decode on its prefill's transfer; prefill ranks used {sorted({leg['rank'] for leg in prefills})}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
