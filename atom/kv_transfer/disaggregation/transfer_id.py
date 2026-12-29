# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Transfer ids that do not come back when a prefill restarts.

A P/D prefill names a finished request in its answer, and the decode names it
back in what it sends for it. Request ids start over with the prefill, and a
decode, or a message queued for the prefill's port, can outlive it: a request id
alone could then name another request's KV. The id on the wire therefore carries
a number the prefill's scheduler draws at its start. Its workers get it with their
first metadata, before any answer can go out, and serve no other id.
"""

from __future__ import annotations

import secrets
from typing import Any

# With a request id inside an int32, a transfer id is exact in a JSON double.
_START_BITS = 22


def new_start_id() -> int:
    """Never 0, which would read as metadata without work."""
    return 1 + secrets.randbelow((1 << _START_BITS) - 1)


def make_transfer_id(req_id: int, start_id: int) -> int:
    return req_id << _START_BITS | start_id


def own_req_id(transfer_id: Any, start_id: int | None) -> int | None:
    """The request ``transfer_id`` names, or None if another start answered it."""
    if not isinstance(transfer_id, int):
        return None
    req_id, start = divmod(transfer_id, 1 << _START_BITS)
    return req_id if start == start_id else None
