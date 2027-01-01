# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The evaluation: what counts as a first choice, and a round trip through a made-up server."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import RECIPE, SAMPLE
from test_rows_and_data import prepare

sys.path.insert(0, str(RECIPE / "eval"))
import evaluate

TOOL = RECIPE / "eval" / "evaluate.py"


@pytest.mark.parametrize(
    ("reply", "team"),
    [
        ('{"ranking": ["Tool-Shed", "greenhouse"]}', "tool-shed"),
        ('I think: {"ranking": ["a"]} or {"ranking": ["b"]}', "a"),
        ('{"note": 1} text\n```json\n{"ranking": ["b"]}\n```', "b"),
        ('{broken {"ranking": "a"}', "a"),
        ('{"ranking": ["", " a "]}', "a"),
        ('{"ranking": []}', None),
        ('{"ranking": ["a"', None),
        ("", None),
        (None, None),
    ],
)
def test_first_choice(reply, team) -> None:
    assert evaluate.first_choice(reply) == team


class Handler(BaseHTTPRequestHandler):
    """Names the first group whose description shares a word with the question."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["reasoning_effort"] == "low" and body["temperature"] == 1.0
        text = body["messages"][0]["content"]
        team = "water-works" if "hose" in text.split("Question:")[1] else "tool-shed"
        reply = {"content": json.dumps({"ranking": [team]}), "reasoning_content": "x"}
        out = {"choices": [{"message": reply, "finish_reason": "stop"}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def run(*args) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(TOOL), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def test_asking_and_scoring(tmp_path) -> None:
    test, out = tmp_path / "t.parquet", tmp_path / "answers.jsonl"
    assert prepare(SAMPLE, test).returncode == 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        r = run(test, "--url", url, "--out", out, "--samples", 2)
        assert r.returncode == 0, r.stderr
        # B and C are right; F's right groups are water-works and greenhouse, and it says tool-shed.
        assert "first choice right: 33.3%" in r.stdout and "6 of 6 tickets" in r.stdout
        # Nothing is asked twice.
        assert (
            "0 answers written"
            in run(test, "--url", url, "--out", out, "--samples", 2).stdout
        )
    finally:
        server.shutdown()
    keep, weights = tmp_path / "keep.txt", tmp_path / "w.json"
    keep.write_text("example-A\nexample-B\n")
    ids = [f"example-{x}" for x in "ABCDEF"]
    weights.write_text(json.dumps({i: 3 if i == "example-B" else 1 for i in ids}))
    r = run(test, "--score", out, "--keep", keep, "--weights", weights)
    assert "first choice right: 75.0%" in r.stdout and "2 of 6 tickets" in r.stdout
    out.write_text("".join(out.read_text().splitlines(True)[1:]))
    assert "same number of answers" in run(test, "--score", out).stderr
