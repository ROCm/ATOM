# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib
import resource
import sys
from types import SimpleNamespace

import pytest

from atom.model_engine import encoder_only
from atom.process_env import raise_memlock_limit, setup_model_runner_process


def _limits(monkeypatch, soft, hard):
    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (soft, hard))
    monkeypatch.setattr(
        resource, "setrlimit", lambda kind, lim: calls.append((kind, lim))
    )
    return calls


@pytest.mark.parametrize("hard", [resource.RLIM_INFINITY, 64 << 30])
def test_the_soft_limit_rises_to_the_hard_limit(monkeypatch, hard):
    calls = _limits(monkeypatch, 8 << 20, hard)

    raise_memlock_limit()

    assert calls == [(resource.RLIMIT_MEMLOCK, (hard, hard))]


def test_a_soft_limit_already_at_the_hard_limit_is_left_alone(monkeypatch):
    calls = _limits(monkeypatch, resource.RLIM_INFINITY, resource.RLIM_INFINITY)

    raise_memlock_limit()

    assert calls == []


def test_a_refused_raise_says_what_fails_and_the_remedy(monkeypatch, caplog):
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (8 << 20, 64 << 30))

    def refuse(kind, lim):
        raise OSError("refused")

    monkeypatch.setattr(resource, "setrlimit", refuse)

    raise_memlock_limit()

    assert "fails with ENOMEM" in caplog.text
    assert "--ulimit memlock=-1:-1" in caplog.text


def test_a_model_runner_worker_raises_its_limit(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.setenv(name, "")  # so what the setup writes is undone
    calls = _limits(monkeypatch, 8 << 20, 64 << 30)

    setup_model_runner_process(
        master_addr="127.0.0.1",
        master_port="8006",
        quick_reduce_int4=False,
        gluon_fused_ar=False,
        mono_poll_sleep_units=None,
    )

    assert calls == [(resource.RLIMIT_MEMLOCK, (64 << 30, 64 << 30))]


def test_the_encoder_only_server_raises_its_limit(monkeypatch):
    calls = _limits(monkeypatch, 8 << 20, 64 << 30)
    config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["NoSuchModel"]))

    with pytest.raises(ValueError, match="does not serve NoSuchModel"):
        encoder_only.create_encoder_only(config)

    assert calls == [(resource.RLIMIT_MEMLOCK, (64 << 30, 64 << 30))]


@pytest.mark.parametrize(
    "server", ["atom.entrypoints.openai.api_server", "atom.entrypoints.atomesh.server"]
)
def test_a_server_raises_its_open_files_before_all_else(monkeypatch, server):
    """The engine processes it starts inherit the limit."""

    class Raised(Exception):
        pass

    def raise_limit():
        raise Raised

    module = importlib.import_module(server)
    monkeypatch.setattr(module, "set_ulimit", raise_limit)
    monkeypatch.setattr(sys, "argv", ["server", "--version", "--no-such-option"])

    with pytest.raises(Raised):
        module.main()
