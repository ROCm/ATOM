# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Conformance kit for ``lmcache_mp`` backends (`mp.api`).

Drives a backend the way ATOM's scheduler and workers do -- registration, the
two-phase lookup, loads and saves, request end, abort and preemption -- with
fake ATOM layouts and requests, injects failures, and checks every answer
against the contract in `mp.api`. Pure Python: it imports only `mp.api`, and
only relatively (``from .. import api``), so a backend's own CI can vendor
``api.py`` with this package beside it (pinned by ATOM commit) and run it
without ATOM installed.

A backend plugs in through a `Harness` (`harness.py`): it builds the backend
over whatever stands in for its server, and lets the kit steer that stand-in
(acknowledge or answer a lookup, finish a transfer, fail the next submission).
`run_conformance(harness)` runs every check; each check is also importable on
its own for a test suite to parametrize.
"""

from .checks import ALL_CHECKS, run_conformance
from .fakes import native_layout, page_layout, transfer_request
from .harness import Harness

# Bumped when a check is added or changes meaning; a vendored copy records the
# ATOM commit it was taken from next to this. 1.1: handles are not releasable
# before they are terminal and are after ``close`` drains them
# (`check_close_drains`); a request that breaks the protocol is a
# ``ValueError``, not a refusal (`check_request_validation`, and short or long
# PAGE block ids in `check_native_block_ids`).
KIT_VERSION = (1, 1)

__all__ = [
    "ALL_CHECKS",
    "KIT_VERSION",
    "Harness",
    "native_layout",
    "page_layout",
    "run_conformance",
    "transfer_request",
]
