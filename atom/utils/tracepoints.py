# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Engine tracepoints: notes (kind, a, b) an external profiler can collect.

Stdlib only. A call site is

    if tracepoints.ON:
        tracepoints.note(tracepoints.PP_BATCH, batch_seq, len(batch.req_ids))

`ON` stays False until a profiler's hook calls `arm(sink)` in the process, so
an unarmed site costs one module attribute read and a branch. Armed, `note`
hands (kind, a, b), three int64s, to the sink and never raises: a sink that
raises is logged and disarmed. A site runs per request or per batch, never per
block or token, never in compiled or captured-graph code.

Ids. `seq.id` and the batch seq name the same request or batch in every process
of one server launch, on every node of it, and nothing outside of it. A note
passes them as they are; a reader qualifies them by the launch the noting
process belongs to (the profiler's hook records host, pid and start time).
`seq.id` also comes back within a launch, after 2^24 requests of one front-end
worker or gRPC port, so equal ids pair by the notes nearest in time. An id that
crosses server launches is a `key`: a P->D transfer's, the transfer key below,
is key(producer IP, producer handshake port, transfer_id). P's handoff params
carry transfer_id to D and D echoes it in each write request (the port tells
apart producers sharing a host). transfer_id is the producer's seq.id, at a PP
producer the string it gives each source ("<seq.id>.<n>"), or on a chunked or
early handoff the string the request came with.

Kinds (readers store the number: never renumber one). a, b:
  REQ_ARRIVE     EngineCore (P head, D): seq.id, key(external request id), the
                 same for every sample of an n > 1 request; 0 without an id
  REQ_ADMIT      EngineCore: seq.id, num_tokens - num_cached_tokens, noted once
                 the blocks are allocated: the tokens past the cached prefix the
                 allocation kept, which can be shorter than the HBM hit. Not the
                 tokens its forwards compute: a P/D receive or an offload load
                 brings some in, and a replay or a refused load recomputes some
                 or all of that prefix. Noted again when an admission is taken
                 back or the request preempted: the last one ran
  PP_BATCH       P head: batch seq, rows (before the metadata goes to the stages)
  PP_STAGE_RECV  P stage k >= 1: batch seq, k
  PP_STAGE_DONE  P stage k >= 1: batch seq (its forward RPC answered: the forward is
                 launched, its GPU work done only where the RPC waited for the
                 sampled ids)
  PD_SUBMIT      P stage / pd-send: transfer key, consumer TP rank << 32 | blocks
                 (write request received from that rank)
  PD_EXEC        P stage / pd-send: transfer key, consumer TP rank << 32 | blocks
                 (a send worker took it)
  PD_DONE        P stage / pd-send: transfer key, consumer TP rank << 32 | ok
                 (written, and write-done sent if the request names an address
                 for it, as every decode's does)
  D_LANDED       D: seq.id, num_cached_tokens << 32 | prompt tokens (the receive
                 is complete; its first decode may still wait for a seat. The
                 cached prefix of its own that the receive's allocation kept)
  D_FIRST        EngineCore: seq.id (first token; on the P head: the prefill's)
  PD_HANDOFF     P head: seq.id, transfer key (prefill done, handoff params built)
  D_RECV         D: transfer key, seq.id (blocks allocated for the receive; not
                 again when a preempted request runs its prompt locally)
  STATE_LOAD_*   worker: seq.id, -1 (a state tier load's codec returned)
  LOAD_JOINT_*   worker: seq.id, load generation (the terminal of an offload load,
                 its KV and state legs together, leaves this rank)
  LOAD_ENGINE_*  EngineCore: seq.id, load generation (every rank reported, and the
                 scheduler connector accepted the generation). A terminal pushed
                 to the PP head is noted after the push, so its LOAD_JOINT note
                 can follow this one
  LOAD_IDENTITY_UNSUPPORTED  either: the kind of a load note whose request id is
                 not an int64, 0
A load generation is `LoadOperationId.generation`, -1 for a load without one.
A chunked or early handoff notes no PD_HANDOFF, PD_EXEC or PD_DONE: its send runs
along the prefill, so there is no prefill -> send -> landing chain to time.
The Mooncake connector alone notes the PD_* kinds and D_RECV, and the base
`Scheduler` alone REQ_ADMIT and D_FIRST (not in-process P/D's `DecodeScheduler`).
The batch seq is the number an armed PP head sends with each batch that has
requests (`PPStageTransport.batch_seq`, from 1); 0 while the head is not armed. It
is unique within one server launch only.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import zlib

logger = logging.getLogger("atom")

ON = False

# 6, 7 and 15 are not reused: other decoders know them as earlier kinds.
REQ_ARRIVE = 1
REQ_ADMIT = 2
PP_BATCH = 3
PP_STAGE_RECV = 4
PP_STAGE_DONE = 5
PD_SUBMIT = 8
PD_EXEC = 9
PD_DONE = 10
D_LANDED = 11
D_FIRST = 12
PD_HANDOFF = 13
D_RECV = 14
STATE_LOAD_OK = 16
STATE_LOAD_FAILED = 17
LOAD_JOINT_OK = 18
LOAD_JOINT_FAILED = 19
LOAD_ENGINE_OK = 20
LOAD_ENGINE_FAILED = 21
LOAD_IDENTITY_UNSUPPORTED = 22

NAMES = {
    REQ_ARRIVE: "req.arrive",
    REQ_ADMIT: "req.admit",
    PP_BATCH: "pp.batch",
    PP_STAGE_RECV: "pp.stage_recv",
    PP_STAGE_DONE: "pp.stage_done",
    PD_SUBMIT: "pd.submit",
    PD_EXEC: "pd.exec",
    PD_DONE: "pd.done",
    D_LANDED: "d.landed",
    D_FIRST: "d.first",
    PD_HANDOFF: "pd.handoff",
    D_RECV: "d.recv",
    STATE_LOAD_OK: "state.load_ok",
    STATE_LOAD_FAILED: "state.load_failed",
    LOAD_JOINT_OK: "load.joint_ok",
    LOAD_JOINT_FAILED: "load.joint_failed",
    LOAD_ENGINE_OK: "load.engine_ok",
    LOAD_ENGINE_FAILED: "load.engine_failed",
    LOAD_IDENTITY_UNSUPPORTED: "load.identity_unsupported",
}

_sink = None
_lock = threading.Lock()  # for `_sink` and `ON` together


def note(kind: int, a: int = 0, b: int = 0) -> None:
    """One note through the armed sink. Never raises: a sink that does is logged
    and disarmed, unless another one has been armed meanwhile."""
    sink = _sink
    if sink is None:  # disarmed since the site read `ON`
        return
    try:
        sink(kind, a, b)
    except Exception:
        _disarm(only=sink)
        with contextlib.suppress(Exception):  # a handler may raise too
            logger.exception("A tracepoint sink raised; it is disarmed")


def key(*parts) -> int:
    """A signed 64-bit id of `parts` (each as its str(), so 7 and "7" agree),
    the same in every process and run, unlike hash()."""
    # A client's request id can hold a lone surrogate, which strict UTF-8 refuses.
    data = "\x1f".join(map(str, parts)).encode("utf-8", "surrogatepass")
    k = zlib.crc32(data) << 32 | zlib.crc32(data[::-1])
    return k - (1 << 64) if k >> 63 else k


def arm(sink) -> None:
    """From the profiler's hook: notes go to sink(kind, a, b) from now on."""
    global _sink, ON
    with _lock:
        _sink = sink
        ON = True


def disarm() -> None:
    _disarm()


def _disarm(only=None) -> None:
    """``only``: just that sink, if no other has been armed since."""
    global _sink, ON
    with _lock:
        if only is None or _sink is only:
            ON = False
            _sink = None


def _disarm_child() -> None:
    """A forked child must not write into its parent's sink. Another thread of the
    parent may have held the lock."""
    global _lock
    _lock = threading.Lock()
    disarm()


os.register_at_fork(after_in_child=_disarm_child)
