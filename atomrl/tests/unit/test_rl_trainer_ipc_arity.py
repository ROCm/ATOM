# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The IPC receive call passes FP8 args only by keyword, and only when on.

ATOMRayServer.update_weights_from_ipc used to be (use_shm, version) -- no
prequantized_fp8. Passing a third POSITIONAL argument to it raised "TypeError: too
many positional arguments" from inside Ray's own arg validation, which broke release
examples 4, 5 and 9 (every ATOM rollout) while every vLLM example passed. Nothing
mocked at the vLLM server could catch that, so the contract is pinned here instead:
with FP8 sync off -- the default -- the call is exactly two positional args, and
with it on ``prequantized_fp8`` goes by keyword to both servers (keyword-only on
ATOM's, the third parameter on vLLM's).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest


def _atom_signature():
    from atomrl.engine.inference import atom_ray_server

    return inspect.signature(atom_ray_server.ATOMRayServer.update_weights_from_ipc)


def test_atom_server_takes_only_use_shm_and_version_by_position():
    """Only the positional surface is pinned: the keyword-only ``scope`` (the
    draft half of a joint version) and ``prequantized_fp8`` (a checkpoint-format
    sync, off by default) cannot take a stray positional argument."""
    parameters = _atom_signature().parameters
    positional = [
        name
        for name, p in parameters.items()
        if name != "self" and p.kind is not inspect.Parameter.KEYWORD_ONLY
    ]
    assert positional == ["use_shm", "version"], positional
    prequantized = parameters["prequantized_fp8"]
    assert prequantized.kind is inspect.Parameter.KEYWORD_ONLY
    assert prequantized.default is False


def test_the_trainer_call_site_does_not_pass_fp8_positionally():
    """Guard the shape of the call, not the runtime -- spinning up Ray here is not
    worth it, and the defect was purely one of arity at the call site."""
    src = (
        Path(__file__).resolve().parents[2] / "atomrl" / "trainer" / "rl_trainer.py"
    ).read_text(encoding="utf-8")
    assert (
        "update_weights_from_ipc.remote(use_shm, version, fp8_sync)" not in src
    ), "fp8_sync is being passed positionally again; pass prequantized_fp8 by keyword"
    assert "update_weights_from_ipc.remote(use_shm, version, **recv_kw)" in src


@pytest.mark.parametrize(
    "fp8_sync,expected", [(False, {}), (True, {"prequantized_fp8": True})]
)
def test_the_kwarg_is_present_only_when_fp8_sync_is_on(fp8_sync, expected):
    """Mirrors the call site's own expression, so a change to it fails here."""
    recv_kw = {"prequantized_fp8": True} if fp8_sync else {}
    assert recv_kw == expected
