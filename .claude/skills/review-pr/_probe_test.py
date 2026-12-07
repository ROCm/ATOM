# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""run_one.sh's model backend health probe (_run_lib.sh model_probe), real curl against a
stub HTTP server on the loopback: a run is classified by what came back on the two request
shapes (OpenAI's /v1/chat/completions, Anthropic's /v1/messages) --
  - a 200 on either is healthy;
  - no answer (connection refused, the probe's timeout) or a 5xx on either is the
    backend's: model;
  - a 401 or 403 is the runner's credential or headers: env, naming them;
  - any other status, a 404 on both shapes among them, is the runner's endpoint: env,
    with the statuses.
The model the probe names is ANTHROPIC_MODEL, else the first the endpoint lists at
/v1/models, else none; with ANTHROPIC_BASE_URL unset (Claude Code's own endpoint and
credential) nothing is probed.
"""

import http.server
import json
import pathlib
import socket
import subprocess
import threading
import time

import pytest

HERE = pathlib.Path(__file__).resolve().parent
OPENAI, ANTHROPIC, MODELS = "/v1/chat/completions", "/v1/messages", "/v1/models"
HANG = "hang"


def serve(codes, listed=None, bodies=None):
    """A server answering each path its status in `codes` (HANG: no answer within the
    probe's timeout), GET /v1/models with `listed` (a list of model ids; None: a 404),
    each POST's JSON body appended to `bodies`; -> (server, base URL)."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != MODELS or listed is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            out = json.dumps({"data": [{"id": m} for m in listed]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if bodies is not None:
                bodies.append((self.path, json.loads(raw)))
            code = codes.get(self.path, 404)
            if code == HANG:
                time.sleep(3)
                code = 200
            self.send_response(code)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def closed_port_url():
    """A loopback URL nothing listens on: connection refused."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def probe(url, **extra):
    """model_probe at `url` (None: ANTHROPIC_BASE_URL unset), with say and fail stubbed:
    what it said, and FAIL:<class>:<why>."""
    script = (
        f". '{HERE}/_run_lib.sh'\n"
        'say() { echo "SAY:$*"; }\n'
        'fail() { echo "FAIL:$1:$3"; exit 5; }\n'
        "model_probe\n"
    )
    env = {"PATH": "/usr/bin:/bin", "ATOM_MODEL_PROBE_TIMEOUT": "1", **extra}
    if url is not None:
        env["ANTHROPIC_BASE_URL"] = url
    proc = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env=env, check=False
    )
    return proc.stdout


@pytest.fixture
def at():
    servers = []

    def start(codes):
        srv, url = serve(codes)
        servers.append(srv)
        return probe(url)

    yield start
    for srv in servers:
        srv.shutdown()


@pytest.mark.parametrize(
    "codes",
    [{OPENAI: 200}, {OPENAI: 404, ANTHROPIC: 200}, {OPENAI: 500, ANTHROPIC: 200}],
)
def test_a_200_on_either_shape_is_healthy(at, codes):
    out = at(codes)
    assert "SAY:model backend ok" in out and "FAIL:" not in out


@pytest.mark.parametrize(
    "codes",
    [
        {OPENAI: 500, ANTHROPIC: 502},
        {OPENAI: 404, ANTHROPIC: 503},
        {OPENAI: 401, ANTHROPIC: 500},
        {OPENAI: HANG, ANTHROPIC: 404},
    ],
)
def test_no_answer_or_a_server_error_is_the_backend(at, codes):
    assert "FAIL:model:model backend unavailable" in at(codes)


def test_a_refused_connection_is_the_backend():
    out = probe(closed_port_url())
    assert "FAIL:model:" in out and "'000' / '000'" in out


@pytest.mark.parametrize("code", [401, 403])
def test_a_refused_credential_is_the_runner_naming_it(at, code):
    out = at({OPENAI: 404, ANTHROPIC: code})
    assert "FAIL:env:" in out and f"'404' / '{code}'" in out
    assert "ANTHROPIC_API_KEY and ANTHROPIC_CUSTOM_HEADERS" in out


@pytest.mark.parametrize(
    "codes", [{OPENAI: 404, ANTHROPIC: 404}, {OPENAI: 400, ANTHROPIC: 422}]
)
def test_any_other_status_is_the_runners_endpoint_with_the_statuses(at, codes):
    out = at(codes)
    seen = f"'{codes[OPENAI]}' / '{codes[ANTHROPIC]}'"
    assert "FAIL:env:" in out and seen in out and "ANTHROPIC_BASE_URL" in out


def probed(listed, **extra):
    """The bodies the probe sent to a server whose OpenAI shape answers 404 and Anthropic
    shape 200, listing `listed` at /v1/models."""
    bodies = []
    srv, url = serve({OPENAI: 404, ANTHROPIC: 200}, listed=listed, bodies=bodies)
    try:
        out = probe(url, **extra)
    finally:
        srv.shutdown()
    assert "FAIL:" not in out
    return bodies


def test_the_model_named_is_anthropic_model_when_set():
    bodies = probed(["listed-a"], ANTHROPIC_MODEL="runner-model")
    assert [b.get("model") for _, b in bodies] == ["runner-model", "runner-model"]


def test_unset_the_model_named_is_the_first_the_endpoint_lists():
    bodies = probed(["listed-a", "listed-b"])
    assert [b.get("model") for _, b in bodies] == ["listed-a", "listed-a"]


def test_unset_and_listing_none_the_probe_names_no_model():
    for listed in (None, []):
        bodies = probed(listed)
        assert [path for path, _ in bodies] == [OPENAI, ANTHROPIC]
        assert all("model" not in b for _, b in bodies)


def test_no_endpoint_named_probes_nothing():
    """ANTHROPIC_BASE_URL unset: Claude Code's own endpoint and credential, not probed."""
    assert probe(None) == ""
