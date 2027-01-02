# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from resource import RLIM_INFINITY, RLIMIT_MEMLOCK
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atom import process_env
from atom.model_engine import encoder_only

LOW, HARD = 8 << 20, 64 << 30


@pytest.fixture
def limits(monkeypatch):
    """`limits(soft, hard)` sets what the process has; returns what it raises."""

    def have(soft, hard):
        calls = []
        monkeypatch.setattr("resource.getrlimit", lambda kind: (soft, hard))
        monkeypatch.setattr("resource.setrlimit", lambda *args: calls.append(args))
        return calls

    return have


@pytest.mark.parametrize("soft, raised", [(LOW, True), (HARD, False)])
def test_a_model_runner_worker_raises_its_limit(monkeypatch, limits, soft, raised):
    for name in ("MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.setenv(name, "")  # so what the setup writes is undone
    calls = limits(soft, HARD)
    process_env.setup_model_runner_process(
        master_addr="127.0.0.1",
        master_port="8006",
        quick_reduce_int4=False,
        gluon_fused_ar=False,
        mono_poll_sleep_units=None,
    )
    assert calls == [(RLIMIT_MEMLOCK, (HARD, HARD))] * raised


def test_the_encoder_only_server_raises_its_limit(limits):
    calls = limits(LOW, HARD)
    config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["NoSuchModel"]))
    with pytest.raises(ValueError, match="does not serve NoSuchModel"):
        encoder_only.create_encoder_only(config)
    assert calls == [(RLIMIT_MEMLOCK, (HARD, HARD))]


def test_a_refused_raise_says_what_fails_and_the_remedy(monkeypatch, limits, caplog):
    limits(LOW, HARD)
    monkeypatch.setattr("resource.setrlimit", Mock(side_effect=OSError))
    process_env.raise_memlock_limit()
    assert "fails with ENOMEM" in caplog.text and "memlock=-1:-1" in caplog.text


@pytest.mark.parametrize("soft, names", [(LOW, str(LOW)), (RLIM_INFINITY, "")])
def test_the_hint_names_the_limit_where_there_is_one(limits, soft, names):
    limits(soft, soft)
    hint = process_env.memlock_hint()
    assert names in hint and ("memlock=-1:-1" in hint) == bool(hint) == bool(names)
