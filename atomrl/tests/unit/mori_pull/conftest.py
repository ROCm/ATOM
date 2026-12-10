# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Skip these tests where MORI's ``mori.pull`` is not installed.

``atomrl.mori_pull`` imports ``mori.pull`` at module level, so without it the test
modules fail at collection rather than skip. CI images do not ship MORI.
"""

import importlib.util


def _has_mori_pull() -> bool:
    try:
        return importlib.util.find_spec("mori.pull") is not None
    except ModuleNotFoundError:  # no ``mori`` package at all
        return False


collect_ignore_glob = [] if _has_mori_pull() else ["test_*.py"]


def pytest_report_header(config):
    if collect_ignore_glob:
        return "mori_pull tests skipped: mori.pull is not installed"
    return None
