# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Offline tests for the paired evaluation CLI and scoring contracts."""

import asyncio
import base64
import gc
import http.client
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from atom.benchmarks.paired import automation, deepswe, multimodal, runner
from atom.benchmarks.paired.__main__ import main
from atom.benchmarks.paired.agent import interact
from atom.benchmarks.paired.client import Chat, Reply, _stream, digest, post
from atom.benchmarks.paired.report import compare
from atom.benchmarks.paired.runner import read


@pytest.fixture
def api(request):
    requests = []
    overlap = getattr(request, "param", None)
    barrier = threading.Barrier(overlap, timeout=5) if overlap else None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if barrier:
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    self.send_error(503, "requests did not overlap")
                    return
            question = body["messages"][-1]["content"][0]["text"]
            capped = question == body["model"] and body["max_tokens"] == 8
            result = {
                "choices": [
                    {
                        "message": {
                            "content": "<think>hidden</think>Answer: B",
                            "reasoning_content": "hidden",
                        },
                        "finish_reason": "length" if capped else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 8},
            }
            if body.get("return_token_ids"):
                result["prompt_token_ids"] = (
                    [4, 9] if body["model"] == "other-ids" else [4, 8]
                )
            self.send_response(200)
            self.end_headers()
            if body.get("stream"):
                delta = {"delta": {"content": "yes"}, "finish_reason": "stop"}
                chunk = {"choices": [delta], "usage": result["usage"]}
                self.wfile.write(
                    b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n"
                )
                return
            self.wfile.write(json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def run_args(output, model="test", url="http://localhost/v1"):
    return ["--url", url, "--model", model, "--output", str(output), "--revision", "v1"]


def media_args(tmp_path, cases):
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text("".join(json.dumps(case) + "\n" for case in cases))
    return ["run", "multimodal", "--input", str(manifest)]


def exact(name, **kwargs):
    return dict(id=name, content=[name], metric="exact", answers=["yes"], **kwargs)


def test_compare_refuses_different_prompt_ids_of_same_length(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("same", system="Answer briefly.")])
    a, b = tmp_path / "a", tmp_path / "b"
    for folder, model in [(a, "test"), (b, "other-ids")]:
        assert main([*args, *run_args(folder, model, url), "--token-ids"]) == 0
    assert len(requests) == 2
    for body in requests:
        assert body["return_token_ids"] is True
        assert body["messages"] == [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": [{"type": "text", "text": "same"}]},
        ]
    x, y = [next(iter(read(path)["rows"].values()))["first"] for path in (a, b)]
    assert x["request"] == y["request"]
    assert x["prompt_tokens"] == y["prompt_tokens"] == 2
    assert x["tokens"] != y["tokens"]
    with pytest.raises(ValueError, match="mismatched pair"):
        main(["compare", str(a), str(b)])


@pytest.mark.parametrize("scenario", ["heartbeats", "busy-heartbeats", "busy-late"])
def test_heartbeats_cannot_extend_request_deadline(scenario):
    released = threading.Event()
    disconnected = threading.Event()
    sent = threading.Event()
    heartbeats = []
    independent = []

    def occupy_loop():
        # Simulate another task scoring synchronously. The worker has to
        # finish without waiting for the asyncio timeout callback.
        independent.append(released.wait(timeout=4))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if scenario != "heartbeats":
                self.server.loop.call_soon_threadsafe(occupy_loop)
            try:
                # Bound even a broken client's wait so the test cannot hang.
                for _ in range(12 if scenario == "busy-late" else 100):
                    self.wfile.write(b": heartbeat\n\n")
                    heartbeats.append(1)
                    time.sleep(0.05)
                if scenario == "busy-late":
                    # Finish after the deadline, within one socket timeout
                    # of the last heartbeat.
                    time.sleep(0.6)
                    self.wfile.write(
                        b'data: {"choices":[{"delta":{"content":"late"},"finish_reason":"stop"}],'
                        b'"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\ndata: [DONE]\n'
                    )
                    sent.set()
            except OSError:
                disconnected.set()

    def tracked_post(*args):
        try:
            return post(*args)
        finally:
            released.set()

    async def request(url):
        server.loop = asyncio.get_running_loop()
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            await Chat(url, "test", {"stream": True}, 1)([])
        # Check before asyncio.run shuts down its executor.
        assert released.is_set()

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        patch("atom.benchmarks.paired.client.post", tracked_post),
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            asyncio.run(request(f"http://127.0.0.1:{server.server_port}/v1"))
            assert len(heartbeats) > 1
            assert (sent if scenario == "busy-late" else disconnected).wait(timeout=2)
            if scenario != "heartbeats":
                assert independent == [True]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("api", [2], indirect=True)
def test_http_workers_overlap_with_one_default_thread(tmp_path, api):
    # The server releases either response only after both requests arrive.
    async def constrained_run(args):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        return await runner.run(args)

    url, requests = api
    out = tmp_path / "parallel"
    args = [
        *media_args(tmp_path, [exact("a"), exact("b")]),
        *run_args(out, url=url),
        "--workers",
        "2",
    ]
    with patch("atom.benchmarks.paired.__main__.run", constrained_run):
        assert main(args) == 0
        assert main(args) == 0  # A complete run has no workers to start.
    assert len(requests) == len(read(out)["rows"]) == 2


def test_streaming_protocol_and_sampling(tmp_path, api):
    url, requests = api
    out = tmp_path / "streamed"
    args = [
        *media_args(tmp_path, [exact("a"), exact("b")]),
        *run_args(out, url=url),
        "--stream",
        "--temperature",
        "0.3",
        "--workers",
        "2",
    ]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--token-ids"])
    assert exc.value.code == 2 and not requests
    assert main(args) == 0
    assert len(requests) == 2
    for body in requests:
        assert body["stream"] is True and body["stream_options"] == {
            "include_usage": True
        }
        assert body["temperature"] == 0.3
        assert "return_token_ids" not in body
    run = read(out)
    assert run["plan"]["workers"] == 2
    assert all(row["scores"]["accuracy"] == [1, 1] for row in run["rows"].values())


def test_equivalent_zero_temperatures_resume_and_compare(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("zero")])
    first, second = tmp_path / "first", tmp_path / "second"
    assert main([*args, *run_args(first, url=url)]) == 0
    for out, value in [(first, "0"), (second, "-0.0")]:
        assert main([*args, *run_args(out, url=url), "--temperature", value]) == 0
    assert len(requests) == 2
    assert read(first)["plan"] == read(second)["plan"]
    assert main(["compare", str(first), str(second)]) == 0


def test_end_to_end_resume_comparison_and_replay(tmp_path, api):
    url, requests = api
    manifest = tmp_path / "cases.jsonl"
    image = tmp_path / "frame.png"
    image.write_bytes(b"frame")
    manifest.write_text(
        "".join(
            json.dumps(
                {
                    "id": s,
                    "metric": "choice",
                    "labels": "ABC",
                    "content": [s, {"image": "frame.png"}],
                    "answers": ["B"],
                }
            )
            + "\n"
            for s in ("left", "right", "both")
        )
    )

    def launch(side, budget=8, *extra, root=tmp_path):
        folder = root / (side + str(budget))
        status = main(
            [
                "run",
                "multimodal",
                "--input",
                str(manifest),
                *run_args(folder, side, url),
                "--token-ids",
                "--max-tokens",
                str(budget),
                "--smoke",
                *extra,
            ]
        )
        assert status == int(budget == 8)
        return folder

    left, right = launch("left"), launch("right")
    launch("left")
    assert len(requests) == 6 and all("answers" not in str(body) for body in requests)
    assert main(["compare", str(left), str(right), "--smoke"]) == 1
    before = read(left)
    assert compare(before, read(right))["metrics"]["accuracy"]["left"] == pytest.approx(
        2 / 3
    )
    for path in left.rglob("*.json"):
        saved = path.read_text()
        assert "hidden" not in saved and "Answer:" not in saved and url not in saved
    a = launch("left", 16, "--replay", str(left), str(right))
    b = launch("right", 16, "--replay", str(right), str(left))
    assert len(requests) == 10
    assert main(["compare", str(a), str(b), "--smoke"]) == 0
    assert read(left) == before
    with pytest.raises(ValueError, match="original run first"):
        launch("left", 32, "--replay", str(right), str(left))
    for extra in ([], ["--seed", "9"]):
        with pytest.raises(ValueError, match="original protocol"):
            launch(
                "left", 32 if extra else 8, "--replay", str(left), str(right), *extra
            )
    assert len(requests) == 10

    # Both peers drifting to the same new token IDs would still match each other.
    def changed_echo(*args):
        return dict(post(*args), prompt_token_ids=[4, 9])

    with patch("atom.benchmarks.paired.client.post", changed_echo):
        for side, original, peer in [("left", left, right), ("right", right, left)]:
            with pytest.raises(ValueError, match="replay input changed"):
                launch(side, 32, "--replay", str(original), str(peer))
            assert not read(tmp_path / (side + "32"), complete=False)["rows"]
        # New originals with the same capped keys and deployment labels but
        # different prompt IDs must invalidate a previously completed replay.
        new = tmp_path / "changed"
        x, y = launch("left", root=new), launch("right", root=new)
        count = len(requests)
        for side, original, peer in [("left", x, y), ("right", y, x)]:
            with pytest.raises(ValueError, match="resume"):
                launch(side, 16, "--replay", str(original), str(peer))
        assert len(requests) == count
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="resume"):
        launch("left")


def test_checkpoints_reject_changed_plan_and_foreign_rows(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("one"), exact("two")])
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        assert main([*args, *run_args(out, url=url), "--revision", out.name]) == 0
    a, b = (first / "rows").glob("*.json")
    original = a.read_bytes()
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="different run or task"):
        read(first)
    a.write_bytes((second / "rows" / a.name).read_bytes())
    with pytest.raises(ValueError, match="different run or task"):
        read(first)
    a.write_bytes(original)
    plan = first / "plan.json"
    data = json.loads(plan.read_text())
    data["plan"]["options"]["seed"] += 1
    plan.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed run plan"):
        read(first)
    assert len(requests) == 4


def test_reject_one_sided_pair_mismatches(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("q", group="g", stratum="s")])
    left, right = tmp_path / "a", tmp_path / "b"
    for out in (left, right):
        assert main([*args, *run_args(out, out.name, url)]) == 0
    compare_args = ["compare", str(left), str(right)]
    assert main(compare_args) == 0
    (path,) = (right / "rows").glob("*.json")
    original = json.loads(path.read_text())
    for change in (
        {"group": digest("other group")},
        {"stratum": digest("other stratum")},
        {"scores": {**original["scores"], "extra": [1, 1]}},
    ):
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises(ValueError, match="mismatched pair"):
            main(compare_args)
    assert len(requests) == 2


def test_matching_corruption_cannot_make_saved_rows_a_pair(tmp_path, api):
    url, requests = api
    args = [*media_args(tmp_path, [exact("q")]), "--token-ids"]
    left, right = tmp_path / "a", tmp_path / "b"
    paths = []
    for out in (left, right):
        assert main([*args, *run_args(out, out.name, url)]) == 0
        (path,) = (out / "rows").glob("*.json")
        paths.append((path, json.loads(path.read_text())))
    assert main(["compare", str(left), str(right)]) == 0

    # Corrupt both peers identically so equality alone cannot catch the error.
    for field, value, error in [
        ("request", "", "missing first request"),
        ("tokens", None, "missing prompt token fingerprint"),
        ("prompt_tokens", None, "missing first prompt usage"),
        ("prompt_tokens", 0, "invalid first prompt usage"),
        ("prompt_tokens", -1, "invalid first prompt usage"),
        ("prompt_tokens", True, "invalid first prompt usage"),
        ("scores", {}, "missing first request or score"),
        ("scores", {"accuracy": [-1, 1]}, "invalid score"),
        ("scores", {"accuracy": [2, 1]}, "invalid score"),
        ("scores", {"accuracy": [1, 2]}, "invalid score"),
        ("scores", {"accuracy": [0, 0]}, "invalid score"),
    ]:
        for path, original in paths:
            row = deepcopy(original)
            if field == "scores":
                row[field] = value
            elif field == "tokens":
                del row["first"][field]
            else:
                row["first"][field] = value
            path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match=error):
            main(["compare", str(left), str(right)])
        with pytest.raises(ValueError, match=error):
            main([*args, *run_args(right, right.name, url)])
    assert len(requests) == 2


def test_refuse_unrelated_output_directory(tmp_path, api):
    url, requests = api
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="empty output directory"):
        main([*media_args(tmp_path, [exact("q")]), *run_args(out, url=url)])
    assert not requests and list(out.iterdir()) == [sentinel]
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize(
    "cases,error",
    [
        ([], "no tasks selected"),
        ([dict(exact("q"), id="")], "non-empty task ID"),
        ([dict(exact("q"), id=3)], "non-empty task ID"),
    ],
)
def test_reject_invalid_selection_before_execution(tmp_path, cases, error):
    out = tmp_path / "out"
    with (
        patch("atom.benchmarks.paired.client.post") as send,
        pytest.raises(ValueError, match=error),
    ):
        main([*media_args(tmp_path, cases), *run_args(out)])
    assert not out.exists()
    send.assert_not_called()


def test_replay_requires_a_capped_pair(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("q")])
    a, b, replay = tmp_path / "a", tmp_path / "b", tmp_path / "replay"
    for out in (a, b):
        assert main([*args, *run_args(out, out.name, url)]) == 0
    with pytest.raises(ValueError, match="no capped pairs"):
        main(
            [
                *args,
                *run_args(replay, a.name, url),
                "--max-tokens",
                "4096",
                "--replay",
                str(a),
                str(b),
            ]
        )
    assert len(requests) == 2 and not replay.exists()


def test_explicit_group_and_implicit_task_do_not_collide(tmp_path, api):
    url, requests = api
    args = media_args(tmp_path, [exact("one"), exact("two", group="one")])
    out = tmp_path / "run"
    assert main([*args, *run_args(out, url=url), "--seed", "7", "--repeats", "3"]) == 0
    assert [body["seed"] for body in requests] == [7, 8, 9] * 2
    left = read(out)
    right = deepcopy(left)
    for key, row in left["rows"].items():
        win = key.startswith(digest("one") + ".")
        row["scores"]["accuracy"] = [int(win), 1]
        right["rows"][key]["scores"]["accuracy"] = [int(not win), 1]
    metric = compare(left, right)["metrics"]["accuracy"]
    assert metric["clusters"] == 2 and metric["pairs"] == 6
    assert metric["ci95_pp"] == [-100, 100]


def test_keep_shared_groups_separate_across_strata(tmp_path, api):
    url, _ = api
    cases = [
        exact(key, group="speaker", stratum=key[0]) for key in ("a1", "a2", "b1", "b2")
    ]
    out = tmp_path / "grouped"
    assert main([*media_args(tmp_path, cases), *run_args(out, url=url)]) == 0
    left = read(out)
    right = deepcopy(left)
    for case in cases:
        key = digest(case["id"]) + ".0"
        winner = left if case["stratum"] == "a" else right
        winner["rows"][key]["scores"]["accuracy"] = [1, 1]
    metric = compare(left, right)["metrics"]["accuracy"]
    assert metric["clusters"] == 2 and metric["pairs"] == 4
    assert metric["ci95_pp"] == [0, 0]


def test_failed_requests_release_media_between_attempts(tmp_path):
    class ImageURL(str):
        pass

    images, peaks = [], []

    # Measure what the runner retains between trials, independently of when
    # the HTTP thread pool releases its last work item.
    async def fail(self, messages):
        image = messages[-1]["content"][0]["image_url"]
        image["url"] = ImageURL(image["url"])
        images.append(weakref.ref(image["url"]))
        await asyncio.sleep(0)
        peaks.append(sum(ref() is not None for ref in images))
        raise ConnectionError("offline")

    (tmp_path / "frame.png").write_bytes(b"x" * 65536)
    case = dict(exact("a"), content=[{"image": "frame.png"}])
    out = tmp_path / "run"
    args = [*media_args(tmp_path, [case]), *run_args(out), "--repeats", "12"]
    with (
        patch.object(Chat, "__call__", fail),
        pytest.raises(ConnectionError, match="offline"),
    ):
        main(args)
    assert len(peaks) == 12 and max(peaks) <= 2
    assert not read(out, complete=False)["rows"]
    attempts = list((out / "attempts").glob("*.json"))
    assert len(attempts) == 12
    assert all(json.loads(p.read_text()) == ["ConnectionError"] for p in attempts)
    with (
        patch("atom.benchmarks.paired.client.post", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        main(args)
    assert sum("interrupted" in p.read_text() for p in attempts) == 1


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_reject_tool_calls_with_text(tmp_path, finish):
    message = {"content": "yes", "tool_calls": [{"index": 0}]}
    data = {
        "choices": [{"delta": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
    }
    with pytest.raises(ValueError, match="unexpected tool calls"):
        _stream([b"data: " + json.dumps(data).encode(), b"data: [DONE]"], Mock())
    media_args(tmp_path, [exact("q")])
    _, _, payload = next(multimodal.cases(tmp_path / "cases.jsonl"))
    chat = AsyncMock(return_value=Reply(message, finish, 2, 1, {}))
    with pytest.raises(ValueError, match="unexpected tool calls"):
        asyncio.run(multimodal.evaluate(chat, payload))


def test_incomplete_stream_and_usage():
    pending = Mock()

    def event(data):
        return b"data: " + json.dumps(data).encode()

    chunks = [
        event({"choices": [{"delta": {"reasoning_content": "private"}}]}),
        event({"choices": [{"delta": {"content": "yes"}, "finish_reason": "stop"}]}),
        event({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
    ]
    assert (
        _stream([*chunks, b"data: [DONE]"], pending)["choices"][0]["message"]["content"]
        == "yes"
    )
    for bad in (chunks, [*chunks[:2], b"data: [DONE]"], [chunks[-1], b"data: [DONE]"]):
        with pytest.raises(ValueError):
            _stream(bad, pending)
    progress = event(
        {
            "choices": [{"delta": {"content": "Answer: "}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
    )
    with pytest.raises(ValueError, match="incomplete stream"):
        _stream([progress, chunks[1], b"data: [DONE]"], pending)
    assert (
        _stream([progress, *chunks, b"data: [DONE]"], pending)["usage"][
            "completion_tokens"
        ]
        == 2
    )


def test_transport_failures_release_requests_without_cyclic_gc(monkeypatch):
    class Body:
        pass

    refs = []

    def fail(url, body, timeout, pending):
        body["marker"] = Body()
        refs.append(weakref.ref(body["marker"]))
        raise ConnectionError("offline")

    async def exercise():
        for _ in range(12):
            with pytest.raises(ConnectionError):
                await Chat("http://localhost/v1", "test", {}, 1)([])

    monkeypatch.setattr("atom.benchmarks.paired.client.post", fail)
    enabled = gc.isenabled()
    gc.disable()
    try:
        # asyncio.run joins executor threads before we inspect the bodies.
        asyncio.run(exercise())
        assert len(refs) == 12 and all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize(
    "scheme,port,expected",
    [("http", "", 80), ("https", "", 443), ("http", ":8000", 8000)],
)
def test_ipv6_loopback(scheme, port, expected):
    cls = (
        http.client.HTTPConnection if scheme == "http" else http.client.HTTPSConnection
    )
    with (
        patch.object(
            cls, "connect", autospec=True, side_effect=ConnectionRefusedError
        ) as connect,
        pytest.raises(ConnectionRefusedError),
    ):
        asyncio.run(Chat(f"{scheme}://[::1]{port}/v1", "test", {}, 1)([]))
    conn = connect.call_args.args[0]
    assert (conn.host, conn.port) == ("::1", expected)


def test_refuse_unsafe_bases_and_non_successful_status():
    with patch(
        "atom.benchmarks.paired.client.http.client.HTTPConnection"
    ) as connection:
        for url in [
            "ftp://host",
            "http:///v1",
            "http://user@host",
            "http://host/?a",
            "http://host/#b",
        ]:
            with pytest.raises(ValueError, match="API base"):
                asyncio.run(Chat(url, "test", {}, 1)([]))
        connection.assert_not_called()
        connection.return_value.getresponse.return_value.status = 302
        with pytest.raises(RuntimeError, match="HTTP status 302"):
            asyncio.run(Chat("http://localhost/v1", "test", {}, 1)([]))
        connection.return_value.request.assert_called_once()
        connection.return_value.getresponse.return_value.close.assert_called_once_with()
        connection.return_value.close.assert_called_once()


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("indices", [[1], [-1], [False], [0.0], [None], ["0"], [0, 0]])
def test_invalid_choices_rejected_before_scoring(tmp_path, stream, indices):
    # Combining both entries in one event would fabricate the exact match "yes".
    parts = ["yes"] if len(indices) == 1 else ["y", "es"]
    choices = [
        {
            "index": index,
            "delta" if stream else "message": {"content": part},
            "finish_reason": None if part == "y" else "stop",
        }
        for index, part in zip(indices, parts)
    ]
    frame = json.dumps(
        {
            "choices": choices,
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }
    ).encode()
    out = tmp_path / "invalid"
    args = [*media_args(tmp_path, [exact("q")]), *run_args(out)]
    with patch("atom.benchmarks.paired.client.http.client.HTTPConnection") as conn:
        response = conn.return_value.getresponse.return_value
        response.status = 200
        if stream:
            args.append("--stream")
            response.__iter__.return_value = iter([b"data: " + frame, b"data: [DONE]"])
        else:
            response.read.return_value = frame
        with pytest.raises(ValueError, match="unexpected .*choice"):
            main(args)
    assert not list((out / "rows").iterdir())


def test_stream_accepts_separate_deltas_until_finish():
    def event(content, finish):
        choice = {"index": 0, "delta": {"content": content}, "finish_reason": finish}
        return b"data: " + json.dumps({"choices": [choice]}).encode()

    frames = [event("y", None), event("es", "stop")]
    usage = b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}'
    done = b"data: [DONE]"
    result = _stream([*frames, usage, done], Mock())
    assert result["choices"][0]["message"]["content"] == "yes"
    with pytest.raises(ValueError, match="unexpected streamed choice"):
        _stream([*frames, frames[-1], usage, done], Mock())


def test_stream_error_closes_response_before_exception_is_released():
    with patch(
        "atom.benchmarks.paired.client.http.client.HTTPConnection"
    ) as connection:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.__iter__.return_value = iter([b'data: {"error": "failed"}', b"more"])
        with pytest.raises(ValueError, match="stream error") as caught:
            asyncio.run(Chat("http://localhost/v1", "test", {"stream": True}, 1)([]))
        # The caller can retain the traceback until the batch finishes.
        assert caught.value.__traceback__ is not None
        response.close.assert_called_once_with()
        connection.return_value.close.assert_called_once_with()


@pytest.mark.parametrize(
    "prompt,completion,finish",
    [
        (True, 1, "stop"),
        (0, 1, "stop"),
        (1, -1, "stop"),
        (1, False, "stop"),
        (1, 1, "unknown"),
    ],
)
def test_refuse_invalid_usage_or_finish(prompt, completion, finish):
    result = {
        "choices": [{"message": {}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }
    with (
        patch("atom.benchmarks.paired.client.post", return_value=result),
        pytest.raises(ValueError, match="token counts|finish reason"),
    ):
        asyncio.run(Chat("http://localhost/v1", "test", {}, 1)([]))


def test_cancelled_request_releases_connection_before_return():
    async def cancel(connection):
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        interrupted = threading.Event()

        def wait_for_disconnect():
            loop.call_soon_threadsafe(reading.set)
            interrupted.wait(timeout=5)
            raise ConnectionResetError

        connection.getresponse.side_effect = wait_for_disconnect
        connection.sock.shutdown.side_effect = lambda how: interrupted.set()
        chat = Chat("http://localhost/v1", "test", {}, 5)
        request = asyncio.create_task(chat([]))
        await asyncio.wait_for(reading.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert interrupted.is_set()
        connection.close.assert_called_once_with()

    with patch("atom.benchmarks.paired.client.http.client.HTTPConnection") as cls:
        asyncio.run(cancel(cls.return_value))


@pytest.mark.parametrize("ids", [None, [1], [1, 2, -1], [1, True, 3], [1, 2.0, 3]])
def test_token_echo_required(tmp_path, monkeypatch, ids):
    def fake_post(*args):
        return {
            "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            "prompt_token_ids": ids,
        }

    out = tmp_path / "echo"
    monkeypatch.setattr("atom.benchmarks.paired.client.post", fake_post)
    with pytest.raises(ValueError, match="invalid prompt token echo"):
        main([*media_args(tmp_path, [exact("q")]), *run_args(out), "--token-ids"])
    assert not list((out / "rows").iterdir())


@pytest.mark.parametrize(
    "text,expected",
    [
        ("B - first\nA", "A"),
        ("B. first\nexplanation", "B"),
        ("**B.** result", "B"),
        ("the answer is A man", ""),
        ("答案是 B", "B"),
        ("Answer: (C)", "C"),
        (r"\boxed{B}", "B"),
        ("B or C", ""),
        ("(A) or (B)", ""),
        ("(A)\n(B)", ""),
        ("A\nB", ""),
        ("(A)\nFinal answer: (B)", "B"),
        ("A. square\nB. circle", ""),
        ("A. square\nB. circle\nexplanation", ""),
        ("A. square\nA or B", ""),
        ("B. a circle", "B"),
        ("B. a square and a circle", "B"),
        ("B. a square or a circle", "B"),
        ("b - a square and a circle", "B"),
        ("A - square b - circle", ""),
        ("(B) a circle", "B"),
        ("A. square\nB. circle\nB", "B"),
        ("A - square\nB - circle\nFinal answer: B", "B"),
        ("Final answer: (B)\nThanks", "B"),
        ("Final answer:\nB", "B"),
        ("A. square\nFinal answer: B\nThanks", "B"),
        ("A. square\nFinal answer: unsure\nThanks", ""),
        ("A. square\nFinal answer: C\nThanks", "C"),
        ("(A) or\n(B)", ""),
        ("(A)\nor\n(B)", ""),
        ("A - square\nor B - circle", ""),
        ("A - square B - circle", ""),
        ("<think>A", ""),
        ("a", "A"),
    ],
)
def test_labels(text, expected):
    assert multimodal.choice_label(text, "ABC") == expected


@pytest.mark.parametrize(
    "answer,reference,valid",
    [
        ("Final answer is: B", "B", True),
        ("Answer is: B", "B", True),
        ("Answer is ： (B)", "B", True),
        ("Final answer is B", "B", True),
        ("Final answer: (B) circle", "B", True),
        ("Final answer: B. circle", "B", True),
        ("Final answer: (B).", "B", True),
        ("Final answer: (A) or (B)", "A", False),
        ("Final answer: (A) or B", "A", False),
        ("Final answer: (a) or (b)", "A", False),
        ("Final answer: (A) / (B)", "A", False),
        ("Final answer: (A) B", "A", False),
        ("Final answer: (A) or b", "A", False),
        ("Final answer: (A) square, (B) circle", "A", False),
        ("Final answer: A. square or B. circle", "A", False),
        ("Final answer: (A", "A", False),
        ("Final answer: A)", "A", False),
        ("Final answer: (A))", "A", False),
        ("Final answer: (A) square (shape", "A", False),
        ("Final answer: (B) circle (shape)", "B", True),
        (r"\boxed{(A) or (B)}", "A", False),
        ("Final answer: C", "A", False),
        ("Answer is: (c)", "A", False),
        (r"\boxed{C}", "A", False),
        ("Final answer: A or B", "A", False),
        ("Final answer: unsure", "A", False),
        ("Answer:", "A", False),
        ("答案是：无法判断", "A", False),
        (r"\boxed{AB}", "A", False),
        (r"\boxed{", "A", False),
    ],
)
def test_explicit_final_choice_overrides_listed_options(
    tmp_path, answer, reference, valid
):
    case = dict(exact("q"), metric="choice", labels="AB", answers=[reference])
    media_args(tmp_path, [case])
    _, _, payload = next(multimodal.cases(tmp_path / "cases.jsonl"))
    text = f"A. square\nB. circle\n{answer}"
    chat = AsyncMock(return_value=Reply({"content": text}, "stop", 5, 10, {}))
    row = asyncio.run(multimodal.evaluate(chat, payload))
    assert row["smoke_ok"] is valid
    assert row["counts"]["unparsed"] == int(not valid)
    assert row["scores"]["accuracy"] == [int(valid), 1]


@pytest.mark.parametrize(
    "text,reference,parsed,score",
    [
        ("Final answer: (A) or\n(B)", "B", False, 0),
        ("Final answer: (A)\nor (B)", "A", False, 0),
        ("Final answer: (A)\nor\n(B)", "B", False, 0),
        ("Final answer: (A)\n/ (B)", "A", False, 0),
        ("Final answer: (A) or b. circle", "A", False, 0),
        ("Final answer: (A) or b\nThanks", "A", False, 0),
        ("Final answer: (B) or a\nThanks", "B", False, 0),
        ("Final answer: (B) or a. square", "B", False, 0),
        ("Final answer: (A) or b - circle", "A", False, 0),
        ("Final answer: (A) or b is correct", "A", False, 0),
        ("Final answer: B. a square and a circle", "B", True, 1),
        ("(A)\nor (B)", "A", False, 0),
        ("A - square B - circle", "A", False, 0),
        ("A - square B is correct", "A", False, 0),
        ("A - square\nB - circle\nA", "A", True, 1),
        ("A. square\nFinal answer: B\nThanks", "A", True, 0),
        ("A. square\nFinal answer: B\nThanks", "B", True, 1),
        ("A. square\nFinal answer: unsure\nThanks", "A", False, 0),
        ("A. square\nFinal answer: C\nThanks", "A", False, 0),
        ("A. square\nFinal answer:\n(B)\nThanks", "B", True, 1),
    ],
)
def test_choice_boundaries(tmp_path, text, reference, parsed, score):
    case = dict(exact("q"), metric="choice", labels="AB", answers=[reference])
    media_args(tmp_path, [case])
    _, _, payload = next(multimodal.cases(tmp_path / "cases.jsonl"))
    chat = AsyncMock(return_value=Reply({"content": text}, "stop", 5, 10, {}))
    row = asyncio.run(multimodal.evaluate(chat, payload))
    assert row["smoke_ok"] is parsed
    assert row["counts"]["unparsed"] == int(not parsed)
    assert row["scores"]["accuracy"] == [score, 1]


@pytest.mark.parametrize(
    "text,reference,expected",
    [
        ("steps\n  MiXeD  \n", "mixed", 1),
        ("2**3", "23", 0),
        ("2**3", "2**3", 1),
        ("选择", "选择", 1),
        ("Answer: A", "A", 0),
        ("<think>", "<think>", 1),
        ("wrong</think>yes", "yes", 0),
        ("<think>hidden</think>yes", "yes", 0),
    ],
)
def test_exact_preserves_literal_answers(tmp_path, text, reference, expected):
    case = {"id": "x", "metric": "exact", "answers": [reference], "content": ["q"]}
    path = tmp_path / "manifest"
    path.write_text(json.dumps(case), encoding="utf-8")
    _, _, payload = next(multimodal.cases(path))
    chat = AsyncMock(return_value=Reply({"content": text}, "stop", 4, 2, {}))
    row = asyncio.run(multimodal.evaluate(chat, payload))
    assert row["scores"]["accuracy"] == [expected, 1]


@pytest.mark.parametrize("inline", [False, True])
def test_inline_reasoning_is_part_of_protocol(tmp_path, monkeypatch, inline):
    def post(url, body, timeout, pending):
        question = body["messages"][-1]["content"][0]["text"]
        text = {
            "inline": "<think>hidden</think>yes",
            "separate": "yes",
            "literal": "say <think> today",
            "unfinished": "<think>\nyes",
        }[question]
        message = {"content": text, "reasoning_content": "hidden"}
        return {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        }

    monkeypatch.setattr("atom.benchmarks.paired.client.post", post)
    cases = [
        exact("inline"),
        exact("separate"),
        exact("unfinished"),
        dict(exact("literal"), metric="wer", answers=["say <think> today"]),
    ]
    out = tmp_path / "run"
    args = [*media_args(tmp_path, cases), *run_args(out)]
    flag = ["--inline-thinking"]
    assert main(args + (flag if inline else [])) == 0
    rows = read(out)["rows"]
    assert rows[digest("inline") + ".0"]["scores"]["accuracy"] == [int(inline), 1]
    assert rows[digest("separate") + ".0"]["scores"]["accuracy"] == [1, 1]
    assert rows[digest("literal") + ".0"]["scores"]["wer"] == [0, 3]
    assert rows[digest("unfinished") + ".0"]["counts"]["empty"] == int(inline)
    with pytest.raises(ValueError, match="resume"):
        main(args + ([] if inline else flag))


def test_reject_changed_media_before_chat(tmp_path):
    path = tmp_path / "frame.png"
    path.write_bytes(b"first")
    media_args(tmp_path, [dict(exact("q"), content=[{"image": path.name}])])
    _, _, payload = next(multimodal.cases(tmp_path / "cases.jsonl"))
    path.write_bytes(b"second")
    chat = AsyncMock()
    with pytest.raises(ValueError, match="media changed"):
        asyncio.run(multimodal.evaluate(chat, payload))
    chat.assert_not_awaited()


def test_media_order_and_partial_wer(tmp_path):
    for name in ["a.png", "b.jpg", "c.wav"]:
        (tmp_path / name).write_bytes(name.encode())
    case = {
        "content": [{"image": "a.png"}, "then", {"image": "b.jpg"}, {"audio": "c.wav"}],
        "system": "Transcribe the recording.",
        "metric": "wer",
        "answers": ["It's a dog!"],
        "id": "test",
    }
    path = tmp_path / "manifest"
    path.write_text(json.dumps(case))
    _, _, payload = next(multimodal.cases(path))
    chat = AsyncMock(return_value=Reply({"content": "IT'S a"}, "length", 9, 2, {}))
    row = asyncio.run(multimodal.evaluate(chat, payload))
    assert not row["smoke_ok"] and row["scores"] == {"wer": [1, 3]}
    system, user = chat.await_args.args[0]
    assert system == {"role": "system", "content": "Transcribe the recording."}
    assert user["role"] == "user"
    content = user["content"]
    assert [part["type"] for part in content] == [
        "image_url",
        "text",
        "image_url",
        "input_audio",
    ]
    for index, mime, data in [(0, "png", b"a.png"), (2, "jpeg", b"b.jpg")]:
        header, encoded = content[index]["image_url"]["url"].split(",", 1)
        assert header == f"data:image/{mime};base64"
        assert base64.b64decode(encoded, validate=True) == data
    assert content[1]["text"] == "then"
    audio = content[3]["input_audio"]
    assert audio["format"] == "wav"
    assert base64.b64decode(audio["data"], validate=True) == b"c.wav"
    with pytest.raises(ValueError, match="outside"):
        multimodal.messages(tmp_path, {"content": [{"image": "../other.png"}]})


def runs():
    left = {
        "plan": {"options": {}, "tasks": {"t.0": "v", "t.1": "v", "u.0": "w"}},
        "rows": {},
    }
    for key in left["plan"]["tasks"]:
        left["rows"][key] = {
            "first": {"request": key, "prompt_tokens": 2},
            "scores": {"wer": [1, 1 if key[0] == "t" else 8]},
            "counts": {},
            "smoke_ok": True,
            "stop": "stop",
        }
    right = deepcopy(left)
    right["rows"]["u.0"]["scores"]["wer"] = [3, 8]
    return left, right


def test_bootstrap_interval_mirrors_when_swapping_runs():
    left, right = runs()
    for run, winner in [(left, "t.0"), (right, "u.0")]:
        del run["plan"]["tasks"]["t.1"], run["rows"]["t.1"]
        for key, row in run["rows"].items():
            row["scores"] = {"accuracy": [int(key == winner), 1]}
    for a, b in [(left, right), (right, left)]:
        metric = compare(a, b, draws=2)["metrics"]["accuracy"]
        assert metric["delta_pp"] == 0
        assert metric["ci95_pp"] == [-100, 100]


def test_cluster_bootstrap_and_corpus_denominator():
    a, b = runs()
    metric = compare(a, b)["metrics"]["wer"]
    assert metric["clusters"] == 2 and metric["pairs"] == 3
    assert metric["delta_pp"] == -20 and metric["left_wins"] == 1
    assert metric["ci95_pp"] == [-25, 0]
    assert compare(b, a)["metrics"]["wer"]["ci95_pp"] == [0, 25]


@pytest.mark.parametrize(
    "error", ["missing", "request", "count", "protocol", "nan", "denominator"]
)
def test_refuse_mispairing(error):
    a, b = runs()
    row = b["rows"]["t.0"]
    if error == "missing":
        del b["rows"]["t.1"]
    elif error == "request":
        row["first"]["request"] = "changed"
    elif error == "count":
        row["first"]["prompt_tokens"] = 4
    elif error == "protocol":
        b["plan"]["options"]["temperature"] = 1
    elif error == "nan":
        row["scores"]["wer"][0] = float("nan")
    else:
        row["scores"]["wer"][1] = 4
    with pytest.raises(ValueError):
        compare(a, b)


TOOLS = [{"type": "function", "function": {"name": "lookup"}}]
CALL = {
    "type": "function",
    "id": "one",
    "function": {"name": "lookup", "arguments": "{}"},
}


def action(calls, finish="tool_calls"):
    return Reply(
        {"tool_calls": calls}, finish, 20, 3, {"request": "x", "prompt_tokens": 20}
    )


@pytest.mark.parametrize(
    "suite,options,flag",
    [
        ("automation", ["--input", "ignored"], "--input"),
        ("multimodal", ["--input", "cases", "--turns", "30"], "--turns"),
        ("automation", ["--inline-thinking"], "--inline-thinking"),
        ("automation", ["--replay", "a", "b"], "--replay"),
        ("deepswe", ["--input", "tasks", "--stream"], "--stream"),
        ("automation", ["--compact-at", "1"], "--compact-at"),
        ("multimodal", ["--input", "cases", "--compact-at", "1"], "--compact-at"),
        ("deepswe", [], "requires --input"),
        ("multimodal", [], "requires --input"),
        ("automation", ["--temperature", "-0.1"], "non-negative"),
        ("automation", ["--seed", "-1"], "non-negative"),
    ],
)
def test_reject_invalid_options_before_planning(suite, options, flag, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", suite, "--dry-run", *options])
    assert exc.value.code == 2 and flag in capsys.readouterr().err.split("error:")[-1]


@pytest.mark.parametrize(
    "flag",
    [
        "--limit",
        "--repeats",
        "--workers",
        "--max-tokens",
        "--timeout",
        "--turns",
        "--compact-at",
        "--draws",
    ],
)
def test_positive_limits(flag, capsys):
    args = (
        ["compare", "a", "b"]
        if flag == "--draws"
        else ["run", "deepswe", "--input", "tasks", "--dry-run"]
    )
    with pytest.raises(SystemExit) as exc:
        main([*args, flag, "0"])
    assert exc.value.code == 2 and "positive integer" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--url", "--model", "--output", "--revision"])
def test_require_run_options(flag, tmp_path, capsys):
    args = run_args(tmp_path / "out")
    i = args.index(flag)
    del args[i : i + 2]
    with pytest.raises(SystemExit) as exc:
        main(["run", "automation", *args])
    assert exc.value.code == 2 and "run needs" in capsys.readouterr().err


def test_compare_rejects_same_directory(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(tmp_path), str(tmp_path / "run" / "..")])
    assert exc.value.code == 2 and "distinct runs" in capsys.readouterr().err


def test_dry_run_only_plans(tmp_path, api, capsys):
    url, requests = api
    output = tmp_path / "out"
    args = media_args(tmp_path, [exact("q")])
    assert main([*args, *run_args(output, url=url), "--repeats", "2", "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tasks"] == 2 and result["plan"]
    assert not output.exists() and not requests


@pytest.mark.parametrize(
    "fields,error",
    [
        ({"metric": "unsupported"}, "invalid multimodal"),
        ({"content": []}, "invalid multimodal"),
        ({"content": "question"}, "invalid multimodal"),
        ({"answers": []}, "invalid multimodal"),
        ({"answers": "yes"}, "invalid multimodal"),
        ({"answers": ["yes", " "]}, "invalid multimodal"),
        ({"answers": [1]}, "invalid multimodal"),
        ({"metric": "choice", "labels": "A", "answers": ["A"]}, "invalid choice"),
        ({"metric": "choice", "labels": "Ab", "answers": ["A"]}, "invalid choice"),
        ({"metric": "choice", "labels": "AB", "answers": ["AB"]}, "invalid choice"),
        ({"metric": "choice", "labels": "AB", "answers": ["A", "C"]}, "invalid choice"),
        ({"metric": "wer", "answers": ["one", "two"]}, "WER requires"),
        ({"metric": "wer", "answers": ["!?"]}, "WER requires"),
    ],
)
def test_reject_invalid_manifest_before_chat(tmp_path, fields, error):
    args = media_args(tmp_path, [dict(exact("q"), **fields)])
    output = tmp_path / "out"
    with (
        patch("atom.benchmarks.paired.client.post") as send,
        pytest.raises(ValueError, match=error),
    ):
        main([*args, *run_args(output)])
    send.assert_not_called()
    assert not output.exists()


@pytest.fixture
def simulator(tmp_path):
    package = tmp_path / "simulator"
    package.mkdir()
    schema = package / "tools.jsonc"
    schema.write_text("{}")
    rows = [
        {"info": json.dumps({"task_name": "first"})},
        {"info": {"task_name": "next"}},
    ]
    dataset = Mock(return_value=rows)
    env = Mock()
    index = package / "index.txt"
    search = SimpleNamespace(
        INDEX_FILE=index,
        SCHEMAS_DIR=package,
        _load_schemas=lambda: {"tools": {"endpoints": ["first", "second"]}},
        _build_index_line=lambda name, endpoint: f"{name}\t{endpoint}",
    )
    modules = {
        "automationbench": SimpleNamespace(__file__=str(package / "__init__.py")),
        "automationbench.domains": SimpleNamespace(
            PUBLIC_DOMAINS=["public"], get_combined_dataset=dataset
        ),
        "automationbench.rubric": SimpleNamespace(create_rubric=lambda: "rubric"),
        "automationbench.runner": SimpleNamespace(AutomationBenchEnv=env),
        "automationbench.tools.api": SimpleNamespace(search=search),
    }
    with (
        patch.dict("sys.modules", modules),
        patch("atom.benchmarks.paired.runner.version", return_value="0.2.1"),
        patch.object(
            automation, "evaluate", side_effect=lambda *_: runs()[0]["rows"]["t.0"]
        ) as evaluate,
    ):
        yield package, rows, dataset, env, evaluate


@pytest.mark.parametrize("changed", ["simulator", "client"])
def test_python_source_drift_blocks_resume_and_pairing(tmp_path, simulator, changed):
    package, _, _, _, evaluate = simulator
    client = tmp_path / "client"
    client.mkdir()
    sources = {"simulator": package / "simulator.py", "client": client / "report.py"}
    for path in sources.values():
        path.write_text("version = 1")
    original, cached, modified = (
        tmp_path / name for name in ("original", "cached", "modified")
    )

    def run(out):
        assert main(["run", "automation", *run_args(out), "--limit", "1"]) == 0

    with patch.object(runner, "__file__", str(client / "runner.py")):
        run(original)
        source = sources[changed]
        source.with_suffix(".pyc").write_bytes(b"cache")
        run(original)
        evaluate.assert_awaited_once()
        run(cached)
        assert compare(read(original), read(cached))["smoke_ok"]
        source.write_text("version = 2")
        with pytest.raises(ValueError, match="resume requires"):
            run(original)
        run(modified)
        with pytest.raises(ValueError, match="different inputs"):
            compare(read(original), read(modified))
        assert evaluate.await_count == 3


def test_automation_plans_public_tasks_and_detects_schema_drift(tmp_path, simulator):
    package, rows, dataset, env, evaluate = simulator
    schema, index = package / "tools.jsonc", package / "index.txt"
    out = tmp_path / "run"
    args = ["run", "automation", *run_args(out), "--limit", "1"]
    assert main(args) == 0
    dataset.assert_called_once_with(["public"])
    env.assert_called_once_with(
        dataset=rows, rubric="rubric", toolset="api", max_turns=30
    )
    assert evaluate.await_args.args[1:] == ((env.return_value, rows[0]), 30)
    plan = read(out)["plan"]
    assert list(plan["tasks"]) == [digest("first") + ".0"]
    assert plan["verifiers"] == "0.2.1"
    assert not index.exists()
    index.write_text("tools\tfirst\ntools\tsecond\n")
    assert main(args) == 0
    index.write_text("tools\tsecond\ntools\tfirst\n")
    with pytest.raises(ValueError, match="resume"):
        main(args)
    other = tmp_path / "other"
    assert main([*args, "--output", str(other)]) == 0
    with pytest.raises(ValueError, match="different inputs"):
        compare(read(out), read(other))
    # A stale cache is ignored by the simulator, even if still on disk.
    os.utime(index, (1, 1))
    assert main(args) == 0
    schema.write_text('{"required":["id"]}')
    with pytest.raises(ValueError, match="resume"):
        main(args)
    assert evaluate.await_count == 2


def test_automation_tracks_runtime_schemas(tmp_path):
    (tmp_path / "simulator.py").write_text("value = 1")
    schemas = tmp_path / "schemas"
    schemas.mkdir()
    schema = schemas / "example.jsonc"
    schema.write_text('{"fields": ["id"]}')
    original = automation.simulator_fingerprint(tmp_path)
    (tmp_path / "cache.pyc").write_bytes(b"cache")
    assert automation.simulator_fingerprint(tmp_path) == original
    schema.write_text('{"fields": ["id", "name"]}')
    assert automation.simulator_fingerprint(tmp_path) != original


@pytest.mark.parametrize("credit,passed", [(0.75, 0), (1.0, 1)])
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
def test_automation_keeps_tool_turns_and_grades_the_same_state(
    credit, passed, reasoning_field
):
    prompt = [{"role": "user", "content": "look up two items"}]
    schema = {
        "name": "lookup",
        "description": "Find an item",
        "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
    }
    state = {"tool_defs": [SimpleNamespace(**schema)]}
    calls = [
        dict(
            CALL,
            id=key,
            function={"name": "lookup", "arguments": json.dumps({"id": i})},
        )
        for i, key in enumerate(("one", "two"), start=1)
    ]
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": str(i)}
        for i, call in enumerate(calls)
    ]
    env = SimpleNamespace(
        setup_state=AsyncMock(return_value=state),
        env_response=AsyncMock(
            side_effect=[
                [SimpleNamespace(model_dump=Mock(return_value=r))] for r in results
            ]
        ),
    )
    first = action(calls[:1])
    first.message.update({"content": "checking", reasoning_field: "turn context"})
    chat = AsyncMock(
        side_effect=[
            first,
            action(calls[1:]),
            Reply({"content": "done"}, "stop", 30, 1, {}),
        ]
    )
    grade = Mock(return_value=credit)
    modules = {
        "automationbench.rubric": SimpleNamespace(partial_credit=grade),
        "verifiers.types": SimpleNamespace(
            AssistantMessage=SimpleNamespace, ToolCall=SimpleNamespace
        ),
    }
    with patch.dict("sys.modules", modules):
        row = asyncio.run(automation.evaluate(chat, (env, {"prompt": prompt}), 3))
    assert chat.await_args.args[0] == [
        *prompt,
        {
            "role": "assistant",
            "content": "checking",
            reasoning_field: "turn context",
            "tool_calls": calls[:1],
        },
        results[0],
        {"role": "assistant", "content": "", "tool_calls": calls[1:]},
        results[1],
    ]
    assert all(
        c.args[1] == [{"type": "function", "function": schema}]
        for c in chat.await_args_list
    )
    assert [c.args[0] for c in env.env_response.await_args_list] == [
        [
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(id="one", name="lookup", arguments='{"id": 1}')
                ]
            )
        ],
        [
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(id="two", name="lookup", arguments='{"id": 2}')
                ]
            )
        ],
    ]
    assert all(c.args[1] is state for c in env.env_response.await_args_list)
    assert grade.call_args.args[0] is state
    assert row["scores"] == {"reward": [credit, 1], "pass": [passed, 1]}
    assert "turn context" not in json.dumps(row) and "reasoning" not in json.dumps(row)


@pytest.mark.parametrize(
    "has_call,content,stop,ok",
    [
        (False, "done", "finished", False),
        (True, " \n", "empty", False),
        (True, "done", "finished", True),
    ],
)
def test_agent_smoke_requires_tool_exchange_and_nonempty_reply(
    has_call, content, stop, ok
):
    replies = [action([CALL])] if has_call else []
    replies.append(Reply({"content": content}, "stop", 10, 1, {}))
    chat = AsyncMock(side_effect=replies)
    execute = AsyncMock(
        return_value=[{"role": "tool", "tool_call_id": CALL["id"], "content": "ok"}]
    )
    row = asyncio.run(interact(chat, [], TOOLS, execute, 2))
    assert execute.await_count == row["counts"].get("calls", 0) == int(has_call)
    assert row["stop"] == stop
    assert row["smoke_ok"] is ok


@pytest.mark.parametrize(
    "calls,finish",
    [
        ([CALL], "length"),
        ([CALL, CALL], "tool_calls"),
        ([], "tool_calls"),
        ([dict(CALL, type="other")], "tool_calls"),
        ([dict(CALL, id="")], "tool_calls"),
        ([dict(CALL, id=42)], "tool_calls"),
        ([dict(CALL, function={"name": "lookup", "arguments": "[]"})], "tool_calls"),
        ([dict(CALL, function={"name": "lookup", "arguments": "1"})], "tool_calls"),
        ([dict(CALL, function={"name": "lookup", "arguments": "["})], "tool_calls"),
        ([dict(CALL, function={"name": "unknown", "arguments": "{}"})], "tool_calls"),
    ],
)
def test_no_execution_on_partial_or_invalid_calls(calls, finish):
    execute = AsyncMock()
    chat = AsyncMock(return_value=action(calls, finish))
    result = asyncio.run(interact(chat, [], TOOLS, execute, 2))
    assert result["stop"] == ("length" if finish == "length" else "malformed")
    assert not result["smoke_ok"]
    execute.assert_not_awaited()


@pytest.mark.parametrize("turns,threshold", [(2, 24), (1, 23)])
def test_skip_compaction_below_threshold_or_on_last_turn(turns, threshold):
    # The tool turn consumes 20 prompt and 3 completion tokens.
    execute = AsyncMock(
        return_value=[{"role": "tool", "tool_call_id": "one", "content": "value"}]
    )
    chat = AsyncMock(
        side_effect=[action([CALL]), Reply({"content": "done"}, "stop", 10, 2, {})]
    )
    result = asyncio.run(
        interact(chat, [], TOOLS, execute, turns, compact_at=threshold)
    )
    assert chat.await_count == turns
    assert all(call.args[1] == TOOLS for call in chat.await_args_list)
    assert "summary_tokens" not in result["counts"]
    assert result["stop"] == ("finished" if turns == 2 else "turn_limit")


@pytest.mark.parametrize(
    "message,finish,accepted",
    [
        ({"content": "short"}, "stop", True),
        ({"content": "short"}, "length", False),
        ({"content": "  "}, "stop", False),
        ({"content": "short", "tool_calls": [CALL]}, "stop", False),
    ],
)
def test_compaction_never_executes_summary(message, finish, accepted):
    prompt = [{"role": "user", "content": "task"}]
    execute = AsyncMock(
        return_value=[{"role": "tool", "tool_call_id": "one", "content": "value"}]
    )
    summary = Reply(message, finish, 30, 2, {})
    chat = AsyncMock(
        side_effect=[
            action([CALL]),
            summary,
            Reply({"content": "done"}, "stop", 10, 2, {}),
        ]
    )
    result = asyncio.run(interact(chat, prompt, TOOLS, execute, 2, compact_at=18))
    last = chat.await_args.args[0]
    assert last[0] == prompt[0] and ("short" in str(last)) == accepted
    assert ("value" in str(last)) != accepted
    if not accepted:
        assert last == [
            *prompt,
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "one", "content": "value"},
        ]
        assert result["counts"]["rejected_summaries"] == 1
    assert result["smoke_ok"] == accepted
    assert result["counts"]["peak_prompt"] == 30
    execute.assert_awaited_once()


def test_compare_takes_maximum_prompt_but_sums_turn_counts():
    rows = {}
    for key, last_prompt in [("a.0", 41), ("b.0", 12)]:
        chat = AsyncMock(
            side_effect=[
                action([CALL]),
                Reply({"content": "done"}, "stop", last_prompt, 2, {}),
            ]
        )
        execute = AsyncMock(
            return_value=[{"role": "tool", "tool_call_id": "one", "content": "ok"}]
        )
        row = asyncio.run(interact(chat, [], TOOLS, execute, 2))
        rows[key] = dict(row, scores={"pass": [1, 1]})
    assert rows["a.0"]["counts"]["peak_prompt"] == 41
    assert rows["b.0"]["counts"]["peak_prompt"] == 20
    left = {"plan": {"options": {}, "tasks": dict.fromkeys(rows, "v")}, "rows": rows}
    result = compare(left, deepcopy(left), draws=2)
    for side in ("left", "right"):
        counts = result[side]["counts"]
        assert counts["peak_prompt"] == 41
        assert counts["input_tokens"] == 20 + 41 + 20 + 12
        assert counts["output_tokens"] == 10
        assert counts["turns"] == 4 and counts["calls"] == 2


@pytest.fixture
def pier_task(tmp_path):
    pytest.importorskip("tomllib")
    root = tmp_path / "tasks"
    folder = root / "example"
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text(
        '[agent]\nnetwork_mode = "no-network"\ntimeout_sec = 60\n'
        '[verifier]\nnetwork_mode = "no-network"\nenvironment_mode = "separate"\n'
        '[[verifier.collect]]\ncommand = "git diff HEAD > /logs/artifacts/model.patch"\n'
    )
    (folder / "test.sh").write_text("exit 0")
    trial = SimpleNamespace(create=AsyncMock())
    configs = SimpleNamespace(
        TaskConfig=SimpleNamespace,
        AgentConfig=SimpleNamespace,
        EnvironmentConfig=SimpleNamespace,
        TrialConfig=lambda **kwargs: SimpleNamespace(trial_name="trial", **kwargs),
    )
    modules = {
        "pier.models.trial.config": configs,
        "pier.trial.trial": SimpleNamespace(Trial=trial),
    }
    with (
        patch.dict("sys.modules", modules),
        patch("atom.benchmarks.paired.runner.version", return_value="0.3.1"),
    ):
        yield folder, trial.create


@pytest.mark.parametrize("change", ["agent", "verifier", "shared", "collection"])
def test_refuse_unsafe_task_before_pier(pier_task, tmp_path, change):
    folder, create = pier_task
    config = folder / "task.toml"
    text = config.read_text()
    if change == "collection":
        text = text.split("[[verifier.collect]]")[0]
    elif change == "shared":
        text = text.replace("separate", "shared")
    else:
        text = text.replace(
            f'[{change}]\nnetwork_mode = "no-network"',
            f'[{change}]\nnetwork_mode = "online"',
        )
    config.write_text(text)
    with pytest.raises(ValueError, match="separate offline"):
        main(
            [
                "run",
                "deepswe",
                "--input",
                str(folder.parent),
                *run_args(tmp_path / "out"),
            ]
        )
    create.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Docker task directory")
def test_pier_rejects_task_directory_alias(pier_task):
    folder, create = pier_task
    (folder.parent / "alias").symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        main(["run", "deepswe", "--input", str(folder.parent), "--dry-run"])
    create.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Docker task directory")
def test_pier_rejects_symlink_inside_task(pier_task, tmp_path):
    folder, create = pier_task
    outside = tmp_path / "outside"
    outside.write_text("external file")
    link = folder / "nested" / "alias"
    link.parent.mkdir()
    link.symlink_to(outside)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="symlink"):
        main(["run", "deepswe", "--input", str(folder.parent), *run_args(out)])
    create.assert_not_awaited()
    assert not out.exists()


@pytest.mark.parametrize(
    "seed,expected", [(0, ["example", "alpha"]), (7, ["gamma", "beta"])]
)
def test_pier_shuffles_before_limit(pier_task, tmp_path, seed, expected):
    folder, create = pier_task
    for name in ("gamma", "alpha", "beta"):
        shutil.copytree(folder, folder.parent / name)
    out = tmp_path / "run"
    args = [
        "run",
        "deepswe",
        "--input",
        str(folder.parent),
        *run_args(out),
        "--seed",
        str(seed),
        "--limit",
        "2",
    ]
    with patch.object(
        deepswe, "collect", side_effect=lambda *_: runs()[0]["rows"]["t.0"]
    ):
        assert main(args) == 0
    assert [call.args[0].task.path.name for call in create.await_args_list] == expected
    plan = read(out)["plan"]
    assert list(plan["tasks"]) == [digest(name) + ".0" for name in expected]
    assert plan["options"]["seed"] == seed


def test_pier_plan_and_controller_options(pier_task, tmp_path, pier_agent, monkeypatch):
    folder, create = pier_task
    out = tmp_path / "run"
    args = [
        "run",
        "deepswe",
        "--input",
        str(folder.parent),
        *run_args(out),
        "--compact-at",
        "99",
        "--turns",
        "7",
        "--timeout",
        "11",
    ]
    with patch.object(
        deepswe, "collect", return_value=runs()[0]["rows"]["t.0"]
    ) as collect:
        assert main(args) == 0
    config = create.await_args.args[0]
    assert config.task.path == folder.resolve()
    assert config.environment.type == "docker"
    assert config.agent.import_path == "atom.benchmarks.paired.pier_agent:PairedAgent"
    assert config.agent.model_name == "test"
    plan = read(out)["plan"]
    assert list(plan["tasks"]) == [digest("example") + ".0"]
    assert plan["pier"] == "0.3.1"
    assert config.agent.kwargs == {
        "task_timeout": 60,
        "compact_at": 99,
        "turns": 7,
        "request_timeout": 11,
        "endpoint": "http://localhost/v1",
        "options": plan["options"],
    }
    collect.assert_called_once_with(
        create.return_value.run.return_value, out.resolve() / "trials" / "trial"
    )

    agent = pier_agent(
        logs_dir=tmp_path, model_name=config.agent.model_name, **config.agent.kwargs
    )
    assert (agent.turns, agent.compact_at, agent.task_timeout) == (7, 99, 60)
    monkeypatch.setitem(pier_agent.run.__globals__, "monotonic", lambda: 100.0)
    monkeypatch.setattr(deepswe, "monotonic", lambda: 103.0)
    call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
    responses = iter(
        [{"tool_calls": [call]}, {"content": "summary"}, {"content": "done"}]
    )

    def respond(url, body, timeout, pending):
        assert (url, body["model"], timeout) == ("http://localhost/v1", "test", 11)
        assert all(body[key] == value for key, value in plan["options"].items())
        message = next(responses)
        finish = "tool_calls" if "tool_calls" in message else "stop"
        return {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 98, "completion_tokens": 1},
        }

    execute = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="work\n0"))
    context = SimpleNamespace()
    with patch("atom.benchmarks.paired.client.post", side_effect=respond) as send:
        asyncio.run(agent.run("task", SimpleNamespace(exec=execute), context))
    execute.assert_awaited_once()
    script = shlex.split(execute.await_args.args[0])
    assert float(script[-3]) == 160 and script[-2] == "pwd"
    first, summary, last = [c.args[1] for c in send.call_args_list]
    assert first["tools"][0]["function"]["name"] == "shell"
    assert (
        "tools" not in summary and summary["messages"][-2]["content"] == "Exit 0\nwork"
    )
    assert last["messages"][-2] == {"role": "assistant", "content": "summary"}
    assert context.metadata["evaluation"]["smoke_ok"]


@pytest.mark.parametrize("during", [False, True])
@pytest.mark.parametrize("change", ["contents", "mode", "read", "empty_dir"])
def test_pier_rechecks_grading_inputs(pier_task, tmp_path, during, change):
    folder, create = pier_task
    script = folder / "test.sh"
    if change == "empty_dir":
        (folder / "empty").mkdir()
    if change in ("mode", "read"):
        if sys.platform != "linux":
            pytest.skip("Linux task file permissions")
        script.chmod(0o755 if change == "mode" else 0o644)
    _, _, payload = next(deepswe.cases(folder.parent, 0))

    def edit():
        if change == "empty_dir":
            (folder / "empty").rmdir()
        elif change in ("mode", "read"):
            script.chmod(0o644 if change == "mode" else 0o600)
        else:
            script.write_text("exit 1")

    if during:
        create.return_value.run.side_effect = edit
    else:
        edit()
    chat = Chat("http://localhost/v1", "test", {}, 11)
    with (
        patch.object(deepswe, "collect") as collect,
        pytest.raises(ValueError, match="task changed"),
    ):
        asyncio.run(deepswe.evaluate(chat, payload, 7, 99, tmp_path))
    assert create.await_count == int(during)
    collect.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux task file permissions")
def test_pier_resume_refuses_changed_executable_bits(pier_task, tmp_path):
    folder, create = pier_task
    script = folder / "test.sh"
    script.chmod(0o755)
    out = tmp_path / "run"
    args = ["run", "deepswe", "--input", str(folder.parent), *run_args(out)]
    with patch.object(deepswe, "collect", return_value=runs()[0]["rows"]["t.0"]):
        assert main(args) == 0
        assert main(args) == 0
        for mode in (0o754, 0o745, 0o655, 0o644):
            script.chmod(mode)
            with pytest.raises(ValueError, match="resume requires"):
                main(args)
        script.chmod(0o755)
        assert main(args) == 0
    create.assert_awaited_once()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux task file permissions")
@pytest.mark.parametrize("change", ["read", "directory_mode", "empty_dir"])
def test_pier_task_permissions_and_empty_dirs_affect_pairing(
    pier_task, tmp_path, change
):
    folder, create = pier_task
    script = folder / "test.sh"
    script.chmod(0o644)
    empty = folder / "fixture" / "empty"
    empty.mkdir(parents=True)
    empty.chmod(0o755)
    left, right = tmp_path / "a", tmp_path / "b"
    args = ["run", "deepswe", "--input", str(folder.parent)]
    with patch.object(
        deepswe, "collect", side_effect=lambda *_: runs()[0]["rows"]["t.0"]
    ):
        assert main([*args, *run_args(left)]) == 0
        if change == "read":
            script.chmod(0o600)
        elif change == "directory_mode":
            empty.chmod(0o700)
        else:
            empty.rmdir()
        with pytest.raises(ValueError, match="resume requires"):
            main([*args, *run_args(left)])
        assert main([*args, *run_args(right)]) == 0
    with pytest.raises(ValueError, match="different inputs"):
        compare(read(left), read(right))
    assert create.await_count == 2


@pytest.fixture
def shell_environment(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Pier uses Bash in Linux containers")

    # Emulate Pier's Bash entry point with fixed, offline test commands.
    def run(script, *, timeout_sec):
        result = subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        assert not result.stderr
        assert len(result.stdout) <= 16_000 + len(b"\ntimeout")
        return SimpleNamespace(
            return_code=result.returncode, stdout=result.stdout.decode(), stderr=None
        )

    return SimpleNamespace(exec=AsyncMock(side_effect=run))


def test_pier_limits_output_before_transfer(shell_environment):
    command = """echo "it's ok" && printf '%01048576d' 0 >&2 && exit 7"""
    output, timed_out = asyncio.run(deepswe.run_command(shell_environment, command))
    assert not timed_out
    assert len(output) == 16_000
    assert output.startswith("Exit 7\nit's ok\n000")


@pytest.mark.parametrize("timeout", [False, True])
def test_pier_stops_detached_descendants(
    shell_environment, tmp_path, monkeypatch, timeout
):
    # The child has its own session and keeps no output descriptors open.
    command = """python3 -I -S -c '
import subprocess as sp
sp.Popen(["bash", "-c", "sleep 1; touch late"], start_new_session=True,
         stdout=sp.DEVNULL, stderr=sp.DEVNULL)
' && touch ready"""
    if timeout:
        monkeypatch.setattr(deepswe, "COMMAND_SECONDS", 0.5)
        command += " && sleep 3"
    output, timed_out = asyncio.run(deepswe.run_command(shell_environment, command))
    assert timed_out == timeout
    assert output == ("Command timed out." if timeout else "Exit 0\n")
    assert (tmp_path / "ready").is_file()
    time.sleep(1)
    assert not (tmp_path / "late").exists()


def test_pier_shell_exit_with_inherited_pipe(shell_environment, tmp_path, monkeypatch):
    monkeypatch.setattr(deepswe, "COMMAND_SECONDS", 0.5)
    # A detached child holding the combined output pipe must not turn the
    # shell's exit status into a timeout.
    command = """python3 -I -S -c '
import subprocess
subprocess.Popen(["bash", "-c", "sleep 1; touch late"], start_new_session=True)
' && printf done && exit 7"""
    assert asyncio.run(deepswe.run_command(shell_environment, command)) == (
        "Exit 7\ndone",
        False,
    )
    time.sleep(1)
    assert not (tmp_path / "late").exists()


def test_pier_closed_pipe_does_not_end_command(shell_environment, monkeypatch):
    monkeypatch.setattr(deepswe, "COMMAND_SECONDS", 0.5)
    command = "exec >/dev/null 2>&1; sleep 2"
    assert asyncio.run(deepswe.run_command(shell_environment, command)) == (
        "Command timed out.",
        True,
    )


@pytest.mark.parametrize("status", [124, 137])
def test_pier_preserves_command_exit_codes(shell_environment, status):
    output, timed_out = asyncio.run(
        deepswe.run_command(shell_environment, f"exit {status}")
    )
    assert not timed_out
    assert output == f"Exit {status}\n"


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError(),
        RuntimeError("Command timed out after 75 seconds"),
        RuntimeError("Docker unavailable"),
    ],
)
def test_pier_command_propagates_backend_errors(error):
    environment = SimpleNamespace(exec=AsyncMock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        asyncio.run(deepswe.run_command(environment, "pwd"))
    assert caught.value is error
    assert environment.exec.await_args.kwargs == {"timeout_sec": 75}


def test_pier_rejects_unconfirmed_cleanup():
    result = SimpleNamespace(return_code=1, stdout="\ntimeout")
    environment = SimpleNamespace(exec=AsyncMock(return_value=result))
    with pytest.raises(RuntimeError, match="confirm"):
        asyncio.run(deepswe.run_command(environment, "pwd"))


def test_pier_expired_budget_never_starts_a_command():
    environment = SimpleNamespace(exec=AsyncMock())
    counts = {"command_timeouts": 1}
    _, timed_out = asyncio.run(
        deepswe.run_command(environment, "pwd", deadline=0, counts=counts)
    )
    assert timed_out and counts["command_timeouts"] == 2
    environment.exec.assert_not_awaited()


def test_pier_dispatch_delay_consumes_budget(shell_environment, tmp_path):
    async def dispatch(script, *, timeout_sec):
        await asyncio.sleep(0.2)
        return await shell_environment.exec(script, timeout_sec=timeout_sec)

    async def exercise():
        return await deepswe.run_command(
            SimpleNamespace(exec=dispatch), "touch too_late", time.monotonic() + 0.1
        )

    assert asyncio.run(exercise()) == ("Command timed out.", True)
    shell_environment.exec.assert_awaited_once()
    assert not (tmp_path / "too_late").exists()


@pytest.mark.parametrize(
    "code,stdout,expected",
    [
        (0, "\ntimeout", asyncio.CancelledError),
        (0, "done\n0", asyncio.CancelledError),
        (1, "\ntimeout", RuntimeError),
        (0, "incomplete", RuntimeError),
    ],
)
def test_pier_cancellation_waits_for_cleanup(pier_run, code, stdout, expected):
    async def cancel():
        started = asyncio.Event()
        cleaned = asyncio.Event()
        finish = asyncio.Event()

        async def execute(script, *, timeout_sec):
            started.set()
            await finish.wait()
            cleaned.set()
            return SimpleNamespace(return_code=code, stdout=stdout)

        environment = SimpleNamespace(exec=execute)
        call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
        agent = SimpleNamespace(
            chat=AsyncMock(return_value=action([call])),
            turns=1,
            compact_at=0,
            task_timeout=10,
        )
        context = SimpleNamespace()
        job = asyncio.create_task(pier_run(agent, "task", environment, context))
        await asyncio.wait_for(started.wait(), timeout=5)
        job.cancel()
        await asyncio.sleep(0)
        assert not job.done()
        finish.set()
        with pytest.raises(
            expected, match="confirm" if expected is RuntimeError else None
        ):
            await job
        assert cleaned.is_set()
        row = context.metadata["evaluation"]
        assert row["counts"]["command_timeouts"] == int(
            code == 0 and stdout == "\ntimeout"
        )
        assert row["counts"]["calls"] == 1 and not row["smoke_ok"]

    asyncio.run(cancel())


@pytest.fixture
def pier_agent():
    # Exercise the controller without installing Pier or starting a container.
    class BaseAgent:
        def __init__(self, logs_dir, model_name):
            self.model_name = model_name

    with patch.dict(
        "sys.modules", {"pier.agents.base": SimpleNamespace(BaseAgent=BaseAgent)}
    ):
        from atom.benchmarks.paired.pier_agent import PairedAgent

    return PairedAgent


@pytest.fixture
def pier_run(pier_agent):
    return pier_agent.run


def test_pier_controller_forwards_remaining_budget(pier_run, monkeypatch):
    # Three seconds of a five-second task have elapsed before the tool call.
    monkeypatch.setitem(pier_run.__globals__, "monotonic", lambda: 100.0)
    monkeypatch.setattr(deepswe, "monotonic", lambda: 103.0)
    call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
    agent = SimpleNamespace(
        chat=AsyncMock(return_value=action([call])),
        turns=1,
        compact_at=0,
        task_timeout=5,
    )
    execute = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="work\n0"))
    asyncio.run(
        pier_run(agent, "task", SimpleNamespace(exec=execute), SimpleNamespace())
    )
    execute.assert_awaited_once()
    script = shlex.split(execute.await_args.args[0])
    assert script[-2] == "pwd" and float(script[-3]) == 105
    assert execute.await_args.kwargs == {"timeout_sec": 75}


def test_pier_controller_compacts_after_tool_turn(pier_run):
    call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
    chat = AsyncMock(
        side_effect=[
            action([call]),
            Reply({"content": "summary"}, "stop", 35, 2, {}),
            Reply({"content": "done"}, "stop", 11, 2, {}),
        ]
    )
    agent = SimpleNamespace(chat=chat, turns=2, compact_at=23, task_timeout=None)
    environment = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="work\n0"))
    )
    context = SimpleNamespace()
    asyncio.run(pier_run(agent, "task", environment, context))
    row = context.metadata["evaluation"]
    assert row["smoke_ok"] and row["counts"]["summaries"] == 1
    assert row["counts"]["peak_prompt"] == 35
    assert chat.await_count == 3
    last = chat.await_args.args[0]
    assert last[-2] == {"role": "assistant", "content": "summary"}
    assert all(m["role"] != "tool" for m in last)
    environment.exec.assert_awaited_once()


@pytest.mark.parametrize(
    "args",
    [{"command": " "}, {"command": "pwd", "extra": 1}, {"command": "echo a\x00b"}],
)
def test_pier_invalid_shell_arguments_fail_smoke(pier_run, args):
    call = dict(CALL, function={"name": "shell", "arguments": json.dumps(args)})
    chat = AsyncMock(
        side_effect=[action([call]), Reply({"content": "done"}, "stop", 11, 2, {})]
    )
    agent = SimpleNamespace(chat=chat, turns=2, compact_at=0, task_timeout=None)
    environment = SimpleNamespace(
        exec=AsyncMock(side_effect=AssertionError("invalid command dispatched"))
    )
    context = SimpleNamespace()
    asyncio.run(pier_run(agent, "task", environment, context))
    environment.exec.assert_not_awaited()
    row = context.metadata["evaluation"]
    assert row["stop"] == "finished" and not row["smoke_ok"]
    assert row["counts"]["invalid_arguments"] == 1
    error = chat.await_args.args[0][-1]
    assert error["role"] == "tool" and error["tool_call_id"] == call["id"]
    assert "Expected a non-empty command" in error["content"]


def test_pier_cancellation_retains_partial_progress(pier_run):
    call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
    chat = AsyncMock(side_effect=[action([call]), asyncio.CancelledError()])
    agent = SimpleNamespace(chat=chat, turns=2, compact_at=0, task_timeout=120)
    timeout = SimpleNamespace(return_code=0, stdout="\ntimeout")
    environment = SimpleNamespace(exec=AsyncMock(return_value=timeout))
    context = SimpleNamespace()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pier_run(agent, "task", environment, context))
    row = context.metadata["evaluation"]
    assert row["first"] == {"request": "x", "prompt_tokens": 20}
    assert row["counts"]["turns"] == row["counts"]["calls"] == 1
    assert row["counts"]["command_timeouts"] == 1
    assert not row["smoke_ok"]


def test_pier_counts_calls_when_cancelled_mid_batch(pier_run):
    call = dict(CALL, function={"name": "shell", "arguments": '{"command":"pwd"}'})
    chat = AsyncMock(return_value=action([call, dict(call, id="two")]))
    agent = SimpleNamespace(chat=chat, turns=1, compact_at=0, task_timeout=None)
    done = SimpleNamespace(return_code=0, stdout="ok\n0")
    environment = SimpleNamespace(
        exec=AsyncMock(side_effect=[done, asyncio.CancelledError()])
    )
    context = SimpleNamespace()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pier_run(agent, "task", environment, context))
    assert environment.exec.await_count == 2
    assert context.metadata["evaluation"]["counts"]["calls"] == 2


def test_pier_transport_timeout_is_not_task_expiry(pier_run):
    agent = SimpleNamespace(
        chat=Chat("", "test", {}, 1), turns=1, compact_at=0, task_timeout=None
    )
    with (
        patch("atom.benchmarks.paired.client.post", side_effect=TimeoutError()),
        pytest.raises(RuntimeError, match="request timed out"),
    ):
        asyncio.run(pier_run(agent, "task", None, SimpleNamespace()))


def test_pier_timeout_before_first_reply(pier_run):
    agent = SimpleNamespace(
        chat=Chat("", "test", {}, 1), turns=1, compact_at=0, task_timeout=None
    )
    context = SimpleNamespace()
    with (
        patch(
            "atom.benchmarks.paired.client.post", side_effect=asyncio.CancelledError()
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        asyncio.run(pier_run(agent, "task", None, context))
    row = context.metadata["evaluation"]
    assert row["first"]["request"] and row["first"]["prompt_tokens"] is None
    assert row["counts"]["missing_first_reply"] == 1
    row.update(stop="agent_timeout", scores={"reward": [0, 1]})
    plan = {"options": {}, "suite": "deepswe", "tasks": {"task.0": "hash"}}
    left = {"plan": plan, "rows": {"task.0": row}}
    right = deepcopy(left)
    peer = right["rows"]["task.0"]
    peer.update(stop="finished", counts={"turns": 1}, smoke_ok=True)
    peer["first"]["prompt_tokens"] = 20
    assert compare(left, right, 10)["metrics"]["reward"]["pairs"] == 1
    peer["first"]["request"] = "different"
    with pytest.raises(ValueError, match="mismatched"):
        compare(left, right)
    plan["options"]["return_token_ids"] = True
    with pytest.raises(ValueError, match="token IDs"):
        compare(left, left)


def test_only_a_pre_reply_timeout_can_lack_saved_usage(pier_task, tmp_path):
    folder, _ = pier_task
    out = tmp_path / "output"
    args = ["run", "deepswe", "--input", str(folder.parent), *run_args(out)]
    timeout = {
        "first": {"request": "hash", "prompt_tokens": None},
        "counts": {"missing_first_reply": 1},
        "stop": "agent_timeout",
        "scores": {"reward": [0, 1]},
        "smoke_ok": False,
    }
    with patch.object(deepswe, "evaluate", return_value=timeout) as evaluate:
        assert main(args) == 0
        assert main(args) == 0
        evaluate.assert_awaited_once()
    (path,) = (out / "rows").glob("*.json")
    original = json.loads(path.read_text())
    for changes in [
        {"stop": "finished"},
        {"counts": {"turns": 1, "missing_first_reply": 1}},
        {"counts": {}},
        {"smoke_ok": True},
        {"first": {"request": "hash"}},
    ]:
        path.write_text(json.dumps(dict(original, **changes)))
        with pytest.raises(ValueError, match="missing first prompt usage"):
            read(out)


@pytest.mark.parametrize("error", ["failed", "redirected"])
def test_reject_untrusted_patch_collection(tmp_path, error):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    patch_path = folder / "model.patch"
    if error == "redirected":
        if sys.platform != "linux":
            pytest.skip("Linux task artifact symlink")
        target = tmp_path / "other.patch"
        target.touch()
        patch_path.symlink_to(target)
    else:
        patch_path.touch()
    entry = {
        "destination": "artifacts/model.patch",
        "type": "file",
        "status": "failed" if error == "failed" else "ok",
    }
    (folder / "manifest.json").write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match="patch collection"):
        deepswe.collect(SimpleNamespace(exception_info=None), tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"destination": "artifacts/other.patch"},
        {"type": "directory"},
        {"metadata": None},
        {"metadata": {"unrelated": True}},
    ],
)
def test_collection_rejects_wrong_entry_or_missing_evaluation(tmp_path, change):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "model.patch").write_bytes(b"patch")
    entry = {"destination": "artifacts/model.patch", "type": "file", "status": "ok"}
    trial = SimpleNamespace(
        exception_info=None,
        agent_result=SimpleNamespace(metadata={"evaluation": {"counts": {}}}),
        verifier_result=SimpleNamespace(
            rewards={
                "f2p_passed": 1,
                "f2p_total": 1,
                "p2p_passed": 1,
                "p2p_total": 1,
                "reward": 1,
            }
        ),
    )
    manifest = artifacts / "manifest.json"
    manifest.write_text(json.dumps([entry]))
    assert deepswe.collect(trial, tmp_path)["scores"]["reward"] == [1, 1]
    if "metadata" in change:
        trial.agent_result.metadata = change["metadata"]
        with pytest.raises(RuntimeError, match="missing agent evaluation"):
            deepswe.collect(trial, tmp_path)
    else:
        manifest.write_text(json.dumps([{**entry, **change}]))
        with pytest.raises(ValueError, match="patch collection"):
            deepswe.collect(trial, tmp_path)


def test_verifier_and_collection(tmp_path):
    rewards = {
        "f2p_passed": 1,
        "f2p_total": 2,
        "p2p_passed": 2,
        "p2p_total": 2,
        "reward": 0,
    }
    expected = {"reward": [0, 1], "partial": [0.75, 1], "f2p": [0.5, 1], "p2p": [1, 1]}
    assert deepswe.scores(rewards) == expected
    assert deepswe.scores({k: float(v) for k, v in rewards.items()}) == expected
    for field, value in [
        ("f2p_passed", 1.5),
        ("f2p_total", 2.5),
        ("p2p_passed", 1.5),
        ("p2p_total", 2.5),
    ]:
        with pytest.raises(ValueError, match="invalid test counts"):
            deepswe.scores({**rewards, field: value})
    with pytest.raises(ValueError, match="no fail-to-pass"):
        deepswe.scores(dict(rewards, f2p_total=0, f2p_passed=0))
    solved = dict(rewards, f2p_passed=2, reward=1)
    full = {"reward": [1, 1], "partial": [1, 1], "f2p": [1, 1], "p2p": [1, 1]}
    assert deepswe.scores(dict(solved, p2p_total=0, p2p_passed=0)) == full
    assert deepswe.scores(dict(solved, reward=0, p2p_total=3, p2p_passed=1)) == {
        "reward": [0, 1],
        "partial": [3 / 5, 1],
        "f2p": [1, 1],
        "p2p": [1 / 3, 1],
    }
    with pytest.raises(ValueError):
        deepswe.scores(dict(rewards, reward=1))
    with pytest.raises(ValueError):
        deepswe.scores(dict(rewards, f2p_passed=4))
    row = {"counts": {}, "stop": "finished", "smoke_ok": True}
    trial = SimpleNamespace(
        exception_info=None,
        agent_result=SimpleNamespace(metadata={"evaluation": row}),
        verifier_result=SimpleNamespace(rewards=rewards),
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "manifest.json").write_text(
        json.dumps(
            [{"destination": "artifacts/model.patch", "type": "file", "status": "ok"}]
        )
    )
    with pytest.raises(ValueError, match="patch"):
        deepswe.collect(trial, tmp_path)
    (artifacts / "model.patch").touch()
    trial.verifier_result.rewards = solved
    result = deepswe.collect(trial, tmp_path)
    assert result["smoke_ok"] and result["scores"] == full
    trial.verifier_result.rewards = rewards
    trial.exception_info = SimpleNamespace(exception_type="AgentTimeoutError")
    result = deepswe.collect(trial, tmp_path)
    assert not result["smoke_ok"] and result["stop"] == "agent_timeout"
    assert result["scores"] == expected
    trial.verifier_result = None
    with pytest.raises(RuntimeError, match="missing verifier rewards"):
        deepswe.collect(trial, tmp_path)
    trial.agent_result.metadata = {
        "evaluation": {"counts": {}, "stop": "finished", "smoke_ok": True}
    }
    trial.exception_info = SimpleNamespace(exception_type="VerifierTimeoutError")
    result = deepswe.collect(trial, tmp_path)
    assert result["stop"] == "verifier_timeout" and result["agent_stop"] == "finished"
    assert not result["smoke_ok"]
    assert result["scores"] == {name: [0, 1] for name in full}
    trial.exception_info.exception_type = "ConnectionError"
    with pytest.raises(RuntimeError):
        deepswe.collect(trial, tmp_path)


def test_policy_contrast_requires_same_server_and_selection(tmp_path):
    left, right = runs()
    for entry in (left, right):
        entry["server"] = "same"
        entry["plan"].update(suite="deepswe", compact_at=0, id="original")
    assert compare(left, right)["comparison"] == "left_minus_right"
    with pytest.raises(ValueError, match="compact and full"):
        compare(left, right, policy=True)
    left["plan"].update(compact_at=100, id="compact")
    with pytest.raises(ValueError):
        compare(left, right)
    result = compare(left, right, policy=True)
    assert result["comparison"] == "compact_minus_full"
    with (
        patch("atom.benchmarks.paired.__main__.read", side_effect=[left, right]),
        patch("atom.benchmarks.paired.__main__.compare", wraps=compare) as report,
    ):
        assert (
            main(
                [
                    "compare",
                    str(tmp_path / "a"),
                    str(tmp_path / "b"),
                    "--policy",
                    "--draws",
                    "17",
                ]
            )
            == 0
        )
        report.assert_called_once_with(left, right, 17, policy=True)
    right["server"] = "other"
    with pytest.raises(ValueError):
        compare(left, right, policy=True)


def test_infrastructure_failure_resumes_only_missing_rows(tmp_path, monkeypatch):
    path = tmp_path / "items.jsonl"
    cases = [
        {"id": name, "content": [name], "answers": ["answer"], "metric": "exact"}
        for name in ["a", "b"]
    ]
    path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    output = tmp_path / "run"
    args = [
        "run",
        "multimodal",
        "--input",
        str(path),
        "--url",
        "http://localhost/v1",
        "--model",
        "test",
        "--revision",
        "one",
        "--output",
        str(output),
    ]
    seen = []

    def post(url, body, timeout, pending):
        seen.append(body["messages"][0]["content"][0]["text"])
        if len(seen) == 1:
            raise TimeoutError
        return {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    monkeypatch.setattr("atom.benchmarks.paired.client.post", post)
    with pytest.raises(TimeoutError):
        main(args)
    with pytest.raises(ValueError, match="incomplete"):
        read(output)
    assert main(args) == 0
    assert seen == ["a", "b", "a"]
    rows = list(read(output)["rows"].values())
    assert sum(row["counts"]["retries"] for row in rows) == 1
    assert all(row["scores"]["accuracy"] == [1, 1] for row in rows)
    with pytest.raises(ValueError, match="resume"):
        main([*args, "--revision", "two"])


def test_refuse_duplicate_inputs(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text(
        (
            json.dumps(
                {"id": "dup", "content": ["a"], "answers": ["a"], "metric": "exact"}
            )
            + "\n"
        )
        * 2
    )
    with pytest.raises(ValueError, match="duplicate"):
        main(["run", "multimodal", "--input", str(path), "--dry-run"])


def test_missing_tool_return():
    chat = AsyncMock(return_value=action([CALL]))
    with pytest.raises(ValueError, match="tool result"):
        asyncio.run(interact(chat, [], TOOLS, AsyncMock(return_value=[]), 2))
