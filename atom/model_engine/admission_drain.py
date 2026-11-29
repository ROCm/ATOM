# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Drain: stop admitting new requests, let the running ones finish, then hold.

``CoreManager.drain()`` sends ``DRAIN_CMD`` to every engine. An engine closes
its admission: requests that arrive from then on are held in arrival order
(``EngineCore._held_reqs``) and reach the scheduler, in that order, when the
admission opens again. Requests the scheduler already has, running or waiting
(a preempted one waits to run again), are not touched: the engine answers when
the scheduler has none left and no KV transfer is pending. The caller then does
what needs an idle engine (a function it runs on every runner through
``collective_rpc``, for one) and sends ``RESUME_ADMISSION_CMD`` (``resume_admission()``).

Refusal and timeout, so that a caller that cannot finish never leaves an engine
closed:

- an engine refuses (error reply, admission untouched) when it is already
  drained by another caller, when it is held (paused, sleeping, fenced by a
  weight sync), and when its engine class cannot (a P/D prefill or decode
  instance, pipeline parallelism);
- the running requests get ``timeout`` seconds to finish; after that the engine
  opens its admission again and answers with an error;
- a drained engine opens its admission again by itself ``hold`` seconds after
  it answered, if no ``RESUME_ADMISSION_CMD`` came;
- ``CoreManager.drain`` sends ``RESUME_ADMISSION_CMD`` to every engine when any
  of them refused or timed out.

There is no preemption: a request that does not finish within ``timeout`` makes
the drain fail. Under DP the engines drain independently and a drained one keeps
taking part in the group's lockstep forwards (it has nothing, which is what an
idle engine does).
"""

from __future__ import annotations

from dataclasses import dataclass

DRAIN_CMD = "drain"
RESUME_ADMISSION_CMD = "resume_admission"


class DrainRefused(RuntimeError):
    """An engine refused, or did not finish, the drain."""


@dataclass
class Drain:
    """One engine's drain in progress."""

    request_id: str | None
    wait_deadline: float  # time.monotonic(): the running requests must be done
    hold_s: float  # how long a drained engine waits for RESUME_ADMISSION_CMD
    started: float
    drained_at: float | None = None
