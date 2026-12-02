# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The pause / resume / sleep / wake_up routes of the API server: the HTTP contract
(bodies, replies, error statuses) over an engine that records its calls."""

import pytest

pytest.importorskip("fastapi")
api_server = pytest.importorskip("atom.entrypoints.openai.api_server")
async_engine = pytest.importorskip("atom.rollout.async_engine")

from fastapi.testclient import TestClient  # noqa: E402


class _Engine:
    """Stands for `AsyncLLMEngine` (patched in): records what the routes call."""

    def __init__(self):
        self.calls = []
        self.pause_id = None
        self.fail = None

    def _run(self, name, *args):
        self.calls.append((name, *args))
        if self.fail is not None:
            raise self.fail

    def pause_generation(self, mode, timeout):
        self._run("pause", mode, timeout)
        self.pause_id = self.pause_id or "p1"
        return self.pause_id

    def resume_generation(self, pause_id=None):
        self._run("resume", pause_id)
        if pause_id not in (None, self.pause_id) and self.pause_id is not None:
            raise RuntimeError("generation is paused by another caller")
        held, self.pause_id = self.pause_id, None
        return held is not None

    def sleep(self, level):
        self._run("sleep", level)
        if level == 2:
            raise ValueError("sleep(level=2) is refused here")

    def wake_up(self, tags):
        self._run("wake", tags)


@pytest.fixture
def server(monkeypatch):
    fake = _Engine()
    monkeypatch.setattr(async_engine, "AsyncLLMEngine", _Engine)
    monkeypatch.setattr(api_server, "engine", fake)
    monkeypatch.setattr(
        api_server,
        "_control_state",
        {"sleep_level": None, "pause_id": None, "pause_mode": None},
    )
    return TestClient(api_server.app), fake


def test_the_routes_are_served_by_the_engine_owning_process():
    assert {
        "/pause_generation",
        "/resume_generation",
        "/sleep",
        "/wake_up",
        "/is_sleeping",
        "/engine_state",
    } <= api_server._ENGINE_ROUTES


def test_pause_then_resume_with_its_id(server):
    client, fake = server

    reply = client.post("/pause_generation", json={"mode": "wait", "timeout": 20})
    assert reply.status_code == 200
    assert reply.json() == {"pause_id": "p1", "mode": "wait"}
    assert fake.calls == [("pause", "wait", 20.0)]
    assert client.get("/engine_state").json() == {
        "sleeping": False,
        "sleep_level": None,
        "paused": True,
        "pause_id": "p1",
        "pause_mode": "wait",
    }

    assert client.post("/resume_generation", json={"pause_id": "p1"}).json() == {
        "resumed": True
    }
    assert client.get("/engine_state").json()["paused"] is False
    assert client.post("/resume_generation").json() == {"resumed": False}


def test_a_second_pause_returns_the_pause_in_force_with_its_mode(server):
    client, _ = server
    client.post("/pause_generation", json={"mode": "wait"})

    again = client.post("/pause_generation", json={"mode": "keep"})

    assert again.json() == {"pause_id": "p1", "mode": "wait"}


def test_a_resume_naming_another_pause_is_a_409_and_ends_nothing(server):
    client, _ = server
    client.post("/pause_generation")

    reply = client.post("/resume_generation", json={"pause_id": "other"})

    assert reply.status_code == 409 and "another caller" in reply.json()["detail"]
    assert client.get("/engine_state").json()["pause_id"] == "p1"


@pytest.mark.parametrize(
    "path, body",
    [
        ("/pause_generation", {"mode": "drain"}),
        ("/pause_generation", {"timeout": 0}),
        ("/pause_generation", {"timeout": 3601}),
        ("/pause_generation", {"timeout": True}),
        ("/resume_generation", {"pause_id": 3}),
        ("/sleep", {"level": 3}),
        ("/sleep", {"level": True}),
        ("/wake_up", {"tags": []}),
        ("/wake_up", {"tags": ["lora"]}),
        ("/wake_up", {"tags": "kv_cache"}),
    ],
)
def test_a_malformed_body_is_a_400_and_reaches_no_engine(server, path, body):
    client, fake = server

    assert client.post(path, json=body).status_code == 400
    assert fake.calls == []


def test_a_body_that_is_not_an_object_is_a_400(server):
    client, _ = server

    assert client.post("/sleep", content=b"[1]").status_code == 400
    assert client.post("/sleep", content=b"{").status_code == 400


def test_sleep_and_wake_up_track_the_state(server):
    client, fake = server
    assert client.get("/is_sleeping").json() == {"is_sleeping": False}

    assert client.post("/sleep").json() == {"sleeping": True, "level": 1}
    assert client.get("/is_sleeping").json() == {"is_sleeping": True}
    assert client.get("/engine_state").json()["sleep_level"] == 1
    assert client.post("/sleep").status_code == 409, "already asleep"

    assert client.post("/wake_up", json={"tags": ["kv_cache"]}).json() == {
        "sleeping": False
    }
    assert client.get("/is_sleeping").json() == {"is_sleeping": False}
    assert client.post("/wake_up").status_code == 409, "not asleep"
    assert fake.calls == [("sleep", 1), ("wake", ["kv_cache"])]


def test_a_wake_up_without_tags_leaves_them_to_the_engine(server):
    client, fake = server
    client.post("/sleep")

    client.post("/wake_up")

    assert fake.calls[-1] == ("wake", None)


def test_a_level_the_engine_refuses_leaves_the_server_awake(server):
    client, _ = server

    reply = client.post("/sleep", json={"level": 2})

    assert reply.status_code == 409 and "level=2" in reply.json()["detail"]
    assert client.get("/is_sleeping").json() == {"is_sleeping": False}


def test_a_failed_sleep_leaves_the_server_marked_asleep_so_wake_up_is_the_way_out(
    server,
):
    client, fake = server
    fake.fail = RuntimeError("an engine did not answer")

    assert client.post("/sleep").status_code == 409
    assert client.get("/is_sleeping").json() == {"is_sleeping": True}

    fake.fail = None
    assert client.post("/wake_up").status_code == 200
    assert client.get("/is_sleeping").json() == {"is_sleeping": False}


def test_a_failed_wake_up_stays_asleep(server):
    client, fake = server
    client.post("/sleep")
    fake.fail = RuntimeError("resume failed")

    assert client.post("/wake_up").status_code == 409
    assert client.get("/is_sleeping").json() == {"is_sleeping": True}


def test_error_statuses_follow_the_failure(server):
    client, fake = server
    fake.fail = TimeoutError("engines still running")
    assert client.post("/pause_generation").status_code == 504
    fake.fail = RuntimeError("wait is not supported with pipeline parallelism")
    refused = client.post("/pause_generation", json={"mode": "wait"})
    assert refused.status_code == 409
    assert "pipeline parallelism" in refused.json()["detail"]
    fake.fail = KeyError("boom")
    assert client.post("/pause_generation").status_code == 500
    assert client.get("/engine_state").json()["paused"] is False


def test_a_server_whose_engine_has_no_control_says_how_to_start_it(monkeypatch):
    class _Plain:
        pass

    monkeypatch.setattr(api_server, "engine", _Plain())
    client = TestClient(api_server.app)

    reply = client.post("/pause_generation")

    assert reply.status_code == 409 and "--enable-sleep-mode" in reply.json()["detail"]


def test_no_engine_is_a_503(monkeypatch):
    monkeypatch.setattr(api_server, "engine", None)

    assert TestClient(api_server.app).post("/sleep").status_code == 503
