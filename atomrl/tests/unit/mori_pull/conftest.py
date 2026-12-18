# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Skip these tests where MORI's ``mori.pull`` is not installed.

``atomrl.mori_pull`` imports ``mori.pull`` at module level, so without it the test
modules fail at collection rather than skip. The AtomRL CPU CI jobs do not install
MORI, so there this suite does not run. Set ``ATOMRL_REQUIRE_MORI_PULL=1`` where MORI
is expected (a ROCm image) to fail instead of skipping.
"""

import importlib.util
import os

import pytest


def _has_mori_pull() -> bool:
    try:
        return importlib.util.find_spec("mori.pull") is not None
    except ModuleNotFoundError:  # no ``mori`` package at all
        return False


if not _has_mori_pull() and os.environ.get("ATOMRL_REQUIRE_MORI_PULL") == "1":
    raise pytest.UsageError("ATOMRL_REQUIRE_MORI_PULL=1 but mori.pull is not installed")

collect_ignore_glob = [] if _has_mori_pull() else ["test_*.py"]


def pytest_report_header(config):
    if collect_ignore_glob:
        return "mori_pull tests skipped: mori.pull is not installed"
    return None
