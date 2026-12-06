# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""run_one.sh's GLM health probe (_run_lib.sh glm_probe), real curl against a stub HTTP
server on the loopback: a run is classified by what came back on the two request shapes
(OpenAI's /v1/chat/completions, Anthropic's /v1/messages) --
  - a 200 on either is healthy;
  - no answer (connection refused, the probe's timeout) or a 5xx on either is the
    backend's: glm;
  - a 401 or 403 is the runner's credential or headers: env, naming them;
  - any other status, a 404 on both shapes among them, is the runner's endpoint: env,
    with the statuses.
"""

import http.server
import pathlib
import socket
import subprocess
import threading
import time

import pytest

HERE = pathlib.Path(__file__).resolve().parent
OPENAI, ANTHROPIC = "/v1/chat/completions", "/v1/messages"
HANG = "hang"


def serve(codes):
    """A server answering each path its status in `codes` (HANG: no answer within the
    probe's timeout); -> (server, base URL)."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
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


def probe(url):
    """glm_probe at `url`, with say and fail stubbed: what it said, and FAIL:<class>:<why>."""
    script = (
        f". '{HERE}/_run_lib.sh'\n"
        'say() { echo "SAY:$*"; }\n'
        'fail() { echo "FAIL:$1:$3"; exit 5; }\n'
        "glm_probe\n"
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "ANTHROPIC_BASE_URL": url,
        "ATOM_GLM_PROBE_TIMEOUT": "1",
    }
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
    assert "SAY:GLM ok" in out and "FAIL:" not in out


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
    assert "FAIL:glm:GLM backend unavailable" in at(codes)


def test_a_refused_connection_is_the_backend():
    out = probe(closed_port_url())
    assert "FAIL:glm:" in out and "'000' / '000'" in out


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
