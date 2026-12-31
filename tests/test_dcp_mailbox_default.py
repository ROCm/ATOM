# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``dcp.comm_backend="auto"`` (the default): which backend it resolves to. The
post-capture check that every rank captured the same mailbox merges reads
`atom.model_ops.dcp_ops`, which imports Triton: it is checked in
tests/compile_only/test_dcp_mailbox_default.py."""

import sys
from types import SimpleNamespace

import pytest

from atom import config as atom_config
from atom.config import Config


def _resolve(monkeypatch, backend, dcp=4, plugin=False, tbo=False, gfx="gfx950"):
    monkeypatch.setattr(atom_config, "is_plugin_mode", lambda: plugin)

    def get_gfx_runtime():
        return gfx

    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.chip_info",
        SimpleNamespace(get_gfx_runtime=get_gfx_runtime),
    )
    cfg = SimpleNamespace(
        dcp_config=SimpleNamespace(comm_backend=backend),
        decode_context_parallel_size=dcp,
        enable_tbo_decode=tbo,
    )
    Config._resolve_dcp_comm_backend(cfg)
    return cfg.dcp_config.comm_backend


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({}, "mailbox"),
        ({"dcp": 1}, "a2a"),
        ({"plugin": True}, "a2a"),
        ({"tbo": True}, "a2a"),
        ({"gfx": "gfx1250"}, "a2a"),
        ({"gfx": "gfx942"}, "a2a"),
    ],
)
def test_auto_takes_the_mailbox_only_where_it_was_validated(monkeypatch, kw, expected):
    assert _resolve(monkeypatch, "auto", **kw) == expected


@pytest.mark.parametrize("backend", ["a2a", "ag_rs", "mailbox"])
def test_an_explicit_backend_is_kept(monkeypatch, backend):
    assert _resolve(monkeypatch, backend, gfx="gfx942") == backend


def test_an_explicit_mailbox_takes_all_to_all_in_plugin_mode(monkeypatch):
    """Plugin mode rebinds its DCP group after the model is built."""
    assert _resolve(monkeypatch, "mailbox", plugin=True) == "a2a"
    assert _resolve(monkeypatch, "mailbox", plugin=True, dcp=1) == "mailbox"
    assert _resolve(monkeypatch, "ag_rs", plugin=True) == "ag_rs"


def test_an_explicit_mailbox_is_refused_next_to_decode_tbo(monkeypatch):
    """Not quietly swapped like `auto`. Checked after `_resolve_tbo`, so a TBO
    it turned off (tbo=False here) no longer refuses the mailbox."""
    with pytest.raises(AssertionError, match="decode TBO"):
        _resolve(monkeypatch, "mailbox", tbo=True)
    assert _resolve(monkeypatch, "mailbox", tbo=False) == "mailbox"
    assert _resolve(monkeypatch, "a2a", tbo=True) == "a2a"
