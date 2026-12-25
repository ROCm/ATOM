# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_PD_IMMEDIATE_OUTPUT: which engines defer their sampled ids."""

from types import SimpleNamespace

import pytest

from atom.model_engine.scheduler import defers_output
from atom.utils import envs
from atom.utils.selector import Family

FLAG = "ATOM_DSPARK_PD_IMMEDIATE_OUTPUT"


def _config(role="kv_producer", method="dspark", pp=1, nested=False):
    kv = {"kv_role": role} if role else {}
    if nested:
        kv = {"kv_connector": "multi", "connectors": [{"kv_role": "offload"}, kv]}
    spec = (
        SimpleNamespace(use_dspark=lambda: method == "dspark")
        if method is not None
        else None
    )
    return SimpleNamespace(
        kv_transfer_config=kv,
        speculative_config=spec,
        pipeline_parallel_size=pp,
    )


@pytest.mark.parametrize("family", list(Family))
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", None])
@pytest.mark.parametrize("pp", [1, 2])
def test_default_preserves_existing_output_decisions(monkeypatch, family, role, pp):
    monkeypatch.delenv(FLAG, raising=False)
    expected = pp == 1 and (role != "kv_producer" or not family.has_recurrent_state)
    assert defers_output(_config(role=role, pp=pp), family) is expected


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("dp", [1, 2, 4])
def test_optin_has_the_same_producer_decision_on_every_dp_rank(monkeypatch, nested, dp):
    monkeypatch.setenv(FLAG, "1")
    for rank in range(dp):
        config = _config(nested=nested)
        config.parallel_config = SimpleNamespace(
            data_parallel_size=dp, data_parallel_rank=rank
        )
        assert defers_output(config, Family.MHA) is False


@pytest.mark.parametrize(
    "role,method,pp",
    [
        ("kv_consumer", "dspark", 1),
        (None, "dspark", 1),
        ("kv_producer", "eagle3", 1),
        ("kv_producer", None, 1),
        ("kv_producer", "dspark", 2),
    ],
)
def test_optin_preserves_other_roles_methods_and_pp(monkeypatch, role, method, pp):
    config = _config(role, method, pp)
    monkeypatch.delenv(FLAG, raising=False)
    previous = defers_output(config, Family.MHA)
    monkeypatch.setenv(FLAG, "1")
    assert defers_output(config, Family.MHA) is previous


@pytest.mark.parametrize(
    "raw,expected",
    [(None, False), ("0", False), ("false", False), ("", False), ("1", True)],
)
def test_registered_flag_default_and_parser(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, raw)
    assert envs.ATOM_DSPARK_PD_IMMEDIATE_OUTPUT is expected


def test_optin_allows_the_scheduler_and_runner_to_share_the_decision(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    config = _config()
    # The scheduler omits family and the runner supplies its resolved family.
    # The producer opt-in resolves before either path needs model metadata.
    assert defers_output(config) is defers_output(config, Family.MHA) is False


def test_optin_handles_a_producer_without_speculative_configuration(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    config = _config()
    del config.speculative_config
    assert defers_output(config, Family.MHA) is True
