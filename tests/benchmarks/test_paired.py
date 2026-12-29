# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Offline tests for the paired evaluation CLI and scoring contracts."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from atom.benchmarks.paired import automation, deepswe, multimodal
from atom.benchmarks.paired.__main__ import main
from atom.benchmarks.paired.agent import interact
from atom.benchmarks.paired.client import Chat, Reply, _stream
from atom.benchmarks.paired.report import compare
from atom.benchmarks.paired.runner import read


@pytest.fixture
def api():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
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
                "prompt_token_ids": [4, 8],
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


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

    def launch(side, budget=8, *extra):
        folder = tmp_path / (side + str(budget))
        status = main(
            [
                "run",
                "multimodal",
                "--input",
                str(manifest),
                "--url",
                url,
                "--model",
                side,
                "--output",
                str(folder),
                "--revision",
                "v1",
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
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="resume"):
        launch("left")


def test_incomplete_stream_and_usage():
    def event(data):
        return b"data: " + json.dumps(data).encode()

    chunks = [
        event({"choices": [{"delta": {"reasoning_content": "private"}}]}),
        event({"choices": [{"delta": {"content": "yes"}, "finish_reason": "stop"}]}),
        event({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
    ]
    assert (
        _stream([*chunks, b"data: [DONE]"])["choices"][0]["message"]["content"] == "yes"
    )
    for bad in (chunks, [*chunks[:2], b"data: [DONE]"], [chunks[-1], b"data: [DONE]"]):
        with pytest.raises(ValueError):
            _stream(bad)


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


def test_token_echo_required(monkeypatch):
    def fake_post(*args):
        return {
            "choices": [{"message": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            "prompt_token_ids": [1],
        }

    monkeypatch.setattr("atom.benchmarks.paired.client.post", fake_post)
    with pytest.raises(ValueError, match="echo"):
        asyncio.run(Chat("", "", {"return_token_ids": True}, 1)([]))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("B - first\nA", "A"),
        ("**B.** result", "B"),
        ("the answer is A man", ""),
        ("答案是 B", "B"),
        ("Answer: (C)", "C"),
        (r"\boxed{B}", "B"),
        ("B or C", ""),
        ("<think>A", ""),
        ("a", "A"),
    ],
)
def test_labels(text, expected):
    assert multimodal.choice_label(text, "ABC") == expected


@pytest.mark.parametrize(
    "text,reference,expected",
    [
        ("steps\n  MiXeD  \n", "mixed", 1),
        ("2**3", "23", 0),
        ("2**3", "2**3", 1),
        ("选择", "选择", 1),
        ("Answer: A", "A", 0),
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


def test_media_order_and_partial_wer(tmp_path):
    for name in ["a.png", "b.jpg", "c.wav"]:
        (tmp_path / name).write_bytes(name.encode())
    case = {
        "content": [{"image": "a.png"}, "then", {"image": "b.jpg"}, {"audio": "c.wav"}],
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
    content = chat.await_args.args[0][0]["content"]
    assert [part["type"] for part in content] == [
        "image_url",
        "text",
        "image_url",
        "input_audio",
    ]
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


def test_automation_keeps_tool_turns_and_grades_the_same_state():
    prompt = [{"role": "user", "content": "look up two items"}]
    state = {
        "tool_defs": [
            SimpleNamespace(name="lookup", description="lookup", parameters={})
        ]
    }
    calls = [CALL, dict(CALL, id="two")]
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
    first.message.update(content="checking", reasoning_content="turn context")
    chat = AsyncMock(
        side_effect=[
            first,
            action(calls[1:]),
            Reply({"content": "done"}, "stop", 30, 1, {}),
        ]
    )
    grade = Mock(return_value=0.75)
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
            "reasoning_content": "turn context",
            "tool_calls": calls[:1],
        },
        results[0],
        {"role": "assistant", "content": "", "tool_calls": calls[1:]},
        results[1],
    ]
    assert [
        c.args[0][0].tool_calls[0].id for c in env.env_response.await_args_list
    ] == ["one", "two"]
    assert all(c.args[1] is state for c in env.env_response.await_args_list)
    assert grade.call_args.args[0] is state
    assert row["scores"] == {"reward": [0.75, 1], "pass": [0, 1]}
    assert "turn context" not in json.dumps(row)


@pytest.mark.parametrize(
    "calls,finish",
    [
        ([CALL], "length"),
        ([CALL, CALL], "tool_calls"),
        ([], "tool_calls"),
        ([dict(CALL, function={"name": "lookup", "arguments": "["})], "tool_calls"),
        ([dict(CALL, function={"name": "unknown", "arguments": "{}"})], "tool_calls"),
    ],
)
def test_no_execution_on_partial_or_invalid_calls(calls, finish):
    execute = AsyncMock()
    chat = AsyncMock(return_value=action(calls, finish))
    result = asyncio.run(interact(chat, [], TOOLS, execute, 2))
    assert not result["smoke_ok"]
    execute.assert_not_awaited()


@pytest.mark.parametrize("accepted", [True, False])
def test_compaction_never_executes_summary(accepted):
    prompt = [{"role": "user", "content": "task"}]
    execute = AsyncMock(
        return_value=[{"role": "tool", "tool_call_id": "one", "content": "value"}]
    )
    summary = Reply(
        {"content": "short"} if accepted else {"tool_calls": [CALL]},
        "stop" if accepted else "tool_calls",
        30,
        2,
        {},
    )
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
    assert result["smoke_ok"] == accepted
    assert result["counts"]["peak_prompt"] == 30
    execute.assert_awaited_once()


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
    _, timed_out = asyncio.run(deepswe.run_command(environment, "pwd", deadline=0))
    assert timed_out
    environment.exec.assert_not_awaited()


def test_pier_cancellation_waits_for_cleanup():
    async def cancel():
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def execute(script, *, timeout_sec):
            started.set()
            await asyncio.sleep(0)
            cleaned.set()
            return SimpleNamespace(return_code=0, stdout="\ntimeout")

        environment = SimpleNamespace(exec=execute)
        job = asyncio.create_task(deepswe.run_command(environment, "pwd"))
        await started.wait()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert cleaned.is_set()

    asyncio.run(cancel())


@pytest.fixture
def pier_run():
    # Exercise the controller without installing Pier or starting a container.
    with patch.dict(
        "sys.modules", {"pier.agents.base": SimpleNamespace(BaseAgent=object)}
    ):
        from atom.benchmarks.paired.pier_agent import PairedAgent

    return PairedAgent.run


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


def test_verifier_and_collection(tmp_path):
    rewards = {
        "f2p_passed": 1,
        "f2p_total": 2,
        "p2p_passed": 2,
        "p2p_total": 2,
        "reward": 0,
    }
    assert deepswe.scores(rewards)["partial"] == [0.75, 1]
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
    assert deepswe.collect(trial, tmp_path)["smoke_ok"]
    trial.exception_info = SimpleNamespace(exception_type="AgentTimeoutError")
    result = deepswe.collect(trial, tmp_path)
    assert not result["smoke_ok"] and result["stop"] == "agent_timeout"
    assert result["scores"] == deepswe.scores(rewards)
    trial.verifier_result = None
    with pytest.raises(RuntimeError, match="missing verifier rewards"):
        deepswe.collect(trial, tmp_path)
    trial.exception_info = SimpleNamespace(exception_type="VerifierTimeoutError")
    result = deepswe.collect(trial, tmp_path)
    assert not result["smoke_ok"] and result["scores"]["partial"] == [0, 1]
    trial.exception_info.exception_type = "ConnectionError"
    with pytest.raises(RuntimeError):
        deepswe.collect(trial, tmp_path)


def test_policy_contrast_requires_same_server_and_selection():
    left, right = runs()
    for entry in (left, right):
        entry["server"] = "same"
        entry["plan"].update(suite="deepswe", compact_at=0, id="original")
    left["plan"].update(compact_at=100, id="compact")
    with pytest.raises(ValueError):
        compare(left, right)
    result = compare(left, right, policy=True)
    assert result["comparison"] == "compact_minus_full"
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
