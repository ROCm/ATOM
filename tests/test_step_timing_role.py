# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`_timing_role` resolves against the REAL engine attribute names.

Two runtime crashes came from this one short method -- an import of a symbol
that does not exist, then `self.config` on a class that stores `_config` --
each costing a full server start to discover. It touches only module-level
names and attributes, so it is checkable without a GPU, an engine, or a model.
"""

from types import SimpleNamespace

from atom.model_engine.engine_core import EngineCore


def _role(obj):
    return EngineCore._timing_role(obj)


def test_resolves_each_role_off_the_private_config():
    for disagg, rs, expect in (
        (True, True, "decode3"),
        (False, True, "prefill3"),
        (False, False, "single3"),
    ):
        e = SimpleNamespace(
            _timing_role_cached=None,
            _config=SimpleNamespace(
                disagg_is_decode=disagg,
                enable_rapidserve=rs,
                parallel_config=SimpleNamespace(data_parallel_rank=3),
            ),
        )
        assert _role(e) == expect


def test_caches_after_the_first_call():
    e = SimpleNamespace(
        _timing_role_cached=None,
        _config=SimpleNamespace(
            disagg_is_decode=True,
            enable_rapidserve=True,
            parallel_config=SimpleNamespace(data_parallel_rank=0),
        ),
    )
    assert _role(e) == "decode0"
    e._config = None  # a cached answer must not re-derive
    assert _role(e) == "decode0"


def test_degrades_rather_than_raising_without_a_config():
    """It labels a log line. Raising out of the engine loop over that is how
    both earlier versions killed every worker."""
    assert _role(SimpleNamespace(_timing_role_cached=None)) == "engine"
    assert (
        _role(SimpleNamespace(_timing_role_cached=None, _config=SimpleNamespace()))
        == "single0"
    )


def test_a_falsy_config_is_still_a_config():
    """`or` is wrong here: a Config defining __bool__/__len__ falls through it
    and the engine logs `role=engine` for every line, silently losing the role
    split a capture was taken for. Measured on the baseline arm."""

    class _Falsy(SimpleNamespace):
        def __bool__(self):
            return False

    e = SimpleNamespace(
        _timing_role_cached=None,
        _config=_Falsy(
            disagg_is_decode=False,
            enable_rapidserve=False,
            parallel_config=SimpleNamespace(data_parallel_rank=5),
        ),
    )
    assert _role(e) == "single5"
