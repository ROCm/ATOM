# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`POST /recapture`: the HTTP contract (body, report, error statuses) over an engine
that records what it is asked."""

import pytest
from fastapi.testclient import TestClient

from atom.entrypoints.openai import api_server
from atom.model_engine.request import EngineDeadError

REPORT = {
    "recaptured": True,
    "restart_required": False,
    "phases": {"drain_s": 1.0, "capture_s": 2.7, "total_s": 3.9},
    "engines": [
        {
            "engine": 0,
            "status": "ok",
            "graphs": "captured",
            "capture_s": 2.7,
            "error": None,
            "restart_required": False,
        }
    ],
}


class _Engine:
    """Stands for `LLMEngine`."""

    def __init__(self):
        self.calls, self.outcome = [], REPORT

    def recapture(self, timeout, capture_timeout):
        self.calls.append((timeout, capture_timeout))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def server(monkeypatch):
    fake = _Engine()
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    monkeypatch.setattr(api_server, "engine", fake)
    return TestClient(api_server.app), fake


def test_it_is_an_engine_route():
    assert "/recapture" in api_server._ENGINE_ROUTES


def test_recapture_route_is_404_when_disabled_by_default(monkeypatch):
    fake = _Engine()
    monkeypatch.delenv("ATOM_ENABLE_RECAPTURE", raising=False)
    monkeypatch.setattr(api_server, "engine", fake)
    client = TestClient(api_server.app)
    for kwargs in ({}, {"json": {"timeout": 0}}, {"content": b"{bad json"}):
        reply = client.post("/recapture", **kwargs)
        assert (
            reply.status_code == 404
            and "ATOM_ENABLE_RECAPTURE" in reply.json()["detail"]
        )
    assert fake.calls == []


def test_enabled_recapture_rejects_invalid_utf8_and_non_finite_json_with_422(server):
    client, fake = server
    for content in (b"\xff\xfe", b'{"timeout": NaN}', b'{"timeout": Infinity}'):
        reply = client.post(
            "/recapture", content=content, headers={"Content-Type": "application/json"}
        )
        assert reply.status_code == 422
    assert fake.calls == []


def test_the_defaults_drain_for_five_minutes_and_the_report_is_the_reply(server):
    client, fake = server

    reply = client.post("/recapture")

    assert reply.status_code == 200 and reply.json() == REPORT
    assert fake.calls == [(300.0, 120.0)]


def test_the_body_sets_the_drain_timeout_and_the_capture_timeout(server):
    client, fake = server

    client.post("/recapture", json={"timeout": 20, "capture_timeout": 45})

    assert fake.calls == [(20.0, 45.0)]


@pytest.mark.parametrize(
    "body",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": 3601},
        {"capture_timeout": 0},
        {"capture_timeout": 3601},
        {"timeout": "soon"},
        [1],
    ],
)
def test_a_malformed_body_is_rejected_and_reaches_no_engine(server, body):
    client, fake = server

    assert client.post("/recapture", json=body).status_code == 422
    assert fake.calls == []


def test_a_refusal_is_a_409_with_its_reason(server):
    client, fake = server
    fake.outcome = RuntimeError("restart required: engine 0: unequal buffers")

    reply = client.post("/recapture")

    assert reply.status_code == 409
    assert "restart required" in reply.json()["detail"]


def test_a_missed_deadline_is_a_504_and_a_dead_engine_a_503(server):
    client, fake = server
    fake.outcome = TimeoutError("did not finish")

    assert client.post("/recapture").status_code == 504
    fake.outcome = EngineDeadError()
    assert client.post("/recapture").status_code == 503


def test_an_engine_that_is_not_ok_is_a_500_that_carries_the_report(server):
    client, fake = server
    engines = [
        {
            **REPORT["engines"][0],
            "status": "failed",
            "graphs": "failed",
            "error": "oom",
        },
        {**REPORT["engines"][0], "engine": 1, "status": "failed", "error": "peer"},
    ]
    fake.outcome = {**REPORT, "recaptured": False, "engines": engines}

    reply = client.post("/recapture")

    body = reply.json()
    assert reply.status_code == 500
    assert body["recaptured"] is False and body["engines"] == engines
    assert body["restart_required"] is False, "a later call tries again"


def test_engines_that_need_a_restart_are_a_500_that_says_so(server):
    client, fake = server
    wedged = {**REPORT["engines"][0], "status": "wedged", "restart_required": True}
    fake.outcome = {
        **REPORT,
        "recaptured": False,
        "restart_required": True,
        "engines": [wedged],
    }

    reply = client.post("/recapture")

    assert reply.status_code == 500 and reply.json()["restart_required"] is True
