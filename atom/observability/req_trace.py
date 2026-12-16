# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-request stage timestamps for finding where requests wait (ATOM_REQ_TRACE).

Off by default: every hook is a no-op bound at import, nothing is installed, no
file is opened and no thread runs. With ATOM_REQ_TRACE=1 a hook appends one
record to an in-memory queue that a daemon thread writes every
ATOM_REQ_TRACE_FLUSH_S seconds (and at exit) as JSON lines to
``$ATOM_REQ_TRACE_DIR/req_<pid>.jsonl``. Timestamps only: no hook changes what
the engine does, and a failing hook is swallowed.

Record fields: ``t`` (time.time()), ``pid``, ``ev`` (event name), ``seq``
(engine sequence id, unique within a process), ``req`` (external request id),
``xfer`` (P/D transfer id, joining a prefill's and a decode's records), ``dp`` /
``pp`` (DP rank / PP stage of the emitting process), plus event fields. The
events and their analysis: docs/observability/req_trace.md,
tools/req_trace/analyze.py.
"""

from __future__ import annotations

import atexit
import collections
import json
import os
import threading
import time
from typing import Any

from atom.utils import envs

ON: bool = envs.ATOM_REQ_TRACE
_DIR = envs.ATOM_REQ_TRACE_DIR
_FLUSH_S = envs.ATOM_REQ_TRACE_FLUSH_S if ON else 2.0
_ctx: dict[str, int] = {"dp": 0, "pp": 0}
_queue: collections.deque = collections.deque(maxlen=1 << 22)
_state: dict[str, Any] = {"thread": None, "file": None, "errors": 0}


def enabled() -> bool:
    return ON


def set_context(*, dp: int | None = None, pp: int | None = None) -> None:
    """The emitting process's DP rank / PP stage, stamped on its records."""
    if dp is not None:
        _ctx["dp"] = int(dp)
    if pp is not None:
        _ctx["pp"] = int(pp)


def flush() -> None:
    """Write every queued record (the writer thread and exit call this)."""
    if not _queue:
        return
    f = _state["file"]
    if f is None:
        os.makedirs(_DIR, exist_ok=True)
        # Held open for the process's life, closed by the interpreter at exit.
        path = os.path.join(_DIR, f"req_{os.getpid()}.jsonl")
        f = _state["file"] = open(path, "a")  # noqa: SIM115
    lines = []
    while True:
        try:
            lines.append(json.dumps(_queue.popleft(), separators=(",", ":")))
        except IndexError:
            break
    f.write("\n".join(lines) + "\n")
    f.flush()


def _loop() -> None:
    while True:
        time.sleep(_FLUSH_S)
        try:
            flush()
        except Exception:  # noqa: BLE001 - tracing must never fail the engine
            _state["errors"] += 1


def _put(event: str, seq_id: Any, req: Any, xfer: Any, fields: dict) -> None:
    rec = {
        "t": time.time(),
        "pid": os.getpid(),
        "ev": event,
        "seq": seq_id,
        "req": req or "",
        "xfer": xfer or "",
        "dp": _ctx["dp"],
        "pp": _ctx["pp"],
    }
    if fields:
        rec.update(fields)
    _queue.append(rec)
    if _state["thread"] is None:
        th = threading.Thread(target=_loop, name="atom-req-trace", daemon=True)
        _state["thread"] = th
        th.start()
        atexit.register(flush)


def _xfer_of(seq: Any) -> str:
    params = getattr(seq, "kv_transfer_params", None)
    if isinstance(params, dict):
        return str(params.get("transfer_id") or "")
    return ""


def _ev(seq: Any, event: str, **fields: Any) -> None:
    try:
        _put(
            event,
            getattr(seq, "id", None),
            getattr(seq, "external_request_id", None),
            _xfer_of(seq),
            fields,
        )
    except Exception:  # noqa: BLE001 - tracing must never fail the engine
        _state["errors"] += 1


def _ev_seq_id(seq_id: Any, event: str, **fields: Any) -> None:
    """An event known only by the engine sequence id (connector completions)."""
    try:
        _put(event, seq_id, "", "", fields)
    except Exception:  # noqa: BLE001 - tracing must never fail the engine
        _state["errors"] += 1


def _ev_xfer(transfer_id: Any, event: str, **fields: Any) -> None:
    """A KV-worker event known only by its P/D transfer id."""
    try:
        _put(event, None, "", str(transfer_id), fields)
    except Exception:  # noqa: BLE001 - tracing must never fail the engine
        _state["errors"] += 1


def _step(batch: Any, fwd_start: float, **fields: Any) -> None:
    """One engine forward call: its composition and how long the call took
    (``fwd_start`` is the time.monotonic() taken before the call)."""
    try:
        dur = time.monotonic() - fwd_start
        _put(
            "step",
            None,
            "",
            "",
            {
                "dur": dur,
                "n_pre": int(getattr(batch, "total_seqs_num_prefill", 0) or 0),
                "tok_pre": int(getattr(batch, "total_tokens_num_prefill", 0) or 0),
                "n_dec": int(getattr(batch, "total_seqs_num_decode", 0) or 0),
                "tok": int(getattr(batch, "total_tokens_num", 0) or 0),
                **fields,
            },
        )
    except Exception:  # noqa: BLE001 - tracing must never fail the engine
        _state["errors"] += 1


def _defer(seq: Any, reason: str | None) -> None:
    """A waiting request the scheduler passed over, and why. Recorded only
    when the reason changes, so a request held on one condition for many
    passes costs one record."""
    if reason is None:
        return
    try:
        if getattr(seq, "_req_trace_defer", None) == reason:
            return
        seq._req_trace_defer = reason
    except Exception:  # noqa: BLE001
        return
    _ev(seq, "defer", reason=reason)


def _noop(*_a: Any, **_k: Any) -> None:
    return None


# Bound once at import: with the flag off a hook is one no-op call.
ev = _ev if ON else _noop
ev_seq_id = _ev_seq_id if ON else _noop
ev_xfer = _ev_xfer if ON else _noop
step = _step if ON else _noop
defer = _defer if ON else _noop

__all__ = [
    "ON",
    "defer",
    "enabled",
    "ev",
    "ev_seq_id",
    "ev_xfer",
    "flush",
    "set_context",
    "step",
]
