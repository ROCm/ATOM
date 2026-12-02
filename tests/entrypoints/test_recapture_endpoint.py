# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`POST /recapture`: the HTTP contract (body, report, error statuses) over an engine
that records what it is asked."""

import pytest

pytest.importorskip("fastapi")
api_server = pytest.importorskip("atom.entrypoints.openai.api_server")

from fastapi.testclient import TestClient

REPORT = {
    "recaptured": True,
    "drained": True,
    "restart_required": False,
    "wedged": False,
    "phases": {"drain_s": 1.0, "capture_s": 2.7, "total_s": 3.9},
    "engines": [
        {
            "engine": 0,
            "status": "ok",
            "graphs": "captured",
            "capture_s": 2.7,
            "error": None,
        }
    ],
}


class _Engine:
    """Stands for `LLMEngine`."""

    def __init__(self):
        self.calls, self.outcome = [], REPORT

    def recapture(self, drain, timeout, capture_timeout):
        self.calls.append((drain, timeout, capture_timeout))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def server(monkeypatch):
    fake = _Engine()
    monkeypatch.setattr(api_server, "engine", fake)
    return TestClient(api_server.app), fake


def test_it_is_an_engine_route():
    assert "/recapture" in api_server._ENGINE_ROUTES


def test_the_defaults_drain_for_five_minutes_and_the_report_is_the_reply(server):
    client, fake = server

    reply = client.post("/recapture")

    assert reply.status_code == 200 and reply.json() == REPORT
    assert fake.calls == [(True, 300.0, 120.0)]


def test_the_body_sets_drain_and_the_drain_timeout(server):
    client, fake = server

    client.post("/recapture", json={"drain": False, "timeout": 20})

    assert fake.calls == [(False, 20.0, 120.0)]


@pytest.mark.parametrize(
    "body",
    [
        {"drain": "yes"},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": 3601},
        {"timeout": True},
        {"timeout": "30"},
    ],
)
def test_a_malformed_body_is_a_400_and_reaches_no_engine(server, body):
    client, fake = server

    assert client.post("/recapture", json=body).status_code == 400
    assert fake.calls == []


def test_a_body_that_is_not_an_object_is_a_400(server):
    client, _ = server

    assert client.post("/recapture", content=b"[1]").status_code == 400
    assert client.post("/recapture", content=b"{").status_code == 400


def test_a_refusal_is_a_409_with_its_reason(server):
    client, fake = server
    fake.outcome = RuntimeError("pipeline parallelism cannot recapture")

    reply = client.post("/recapture")

    assert reply.status_code == 409
    assert "pipeline parallelism cannot recapture" in reply.json()["detail"]


def test_a_missed_deadline_is_a_504(server):
    client, fake = server
    fake.outcome = TimeoutError("did not finish")

    assert client.post("/recapture").status_code == 504


def test_an_unexpected_failure_is_a_500(server):
    client, fake = server
    fake.outcome = KeyError("boom")

    assert client.post("/recapture").status_code == 500


def test_an_engine_that_is_not_ok_is_a_500_that_carries_the_report(server):
    client, fake = server
    engines = [
        {
            **REPORT["engines"][0],
            "status": "degraded",
            "graphs": "eager",
            "error": "oom",
        },
        {"engine": 1, "status": "failed", "error": "no pool"},
    ]
    fake.outcome = {**REPORT, "recaptured": False, "engines": engines}

    reply = client.post("/recapture")

    body = reply.json()
    assert reply.status_code == 500
    assert body["recaptured"] is False and body["engines"] == engines
    assert body["detail"] == "recapture: engine 0: oom; engine 1: no pool"


def test_no_engine_is_a_503(monkeypatch):
    monkeypatch.setattr(api_server, "engine", None)

    assert TestClient(api_server.app).post("/recapture").status_code == 503


def test_a_wedged_report_is_a_504_that_carries_it(server):
    client, fake = server
    fake.outcome = {
        **REPORT,
        "recaptured": False,
        "wedged": True,
        "restart_required": True,
    }

    reply = client.post("/recapture")

    assert reply.status_code == 504 and reply.json()["restart_required"] is True


def test_engines_that_serve_eagerly_but_need_a_restart_are_a_500_that_says_so(server):
    client, fake = server
    engines = [
        {
            "engine": 0,
            "status": "degraded",
            "graphs": "failed",
            "error": "unequal",
            "restart_required": True,
        }
    ]
    fake.outcome = {
        **REPORT,
        "recaptured": False,
        "restart_required": True,
        "engines": engines,
    }

    reply = client.post("/recapture")

    assert reply.status_code == 500 and reply.json()["restart_required"] is True
