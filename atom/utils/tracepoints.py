# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Engine tracepoints: notes (kind, a, b) an external profiler can collect.

Stdlib only. A call site is

    if tracepoints.ON:
        tracepoints.note(tracepoints.PD_SUBMIT, xfer_key, n_blocks)

`ON` stays False until a profiler's hook calls `arm(sink)` in the process, so
an unarmed site costs one module attribute read and a branch. Armed, `note`
hands (kind, a, b) to the sink and never raises: an a or b of None counts as 0,
and the sink may drop a value that is not an int64. A site runs per request or
per batch, never per block or token, never in compiled or captured-graph code.

Ids. `seq.id` is unique within one server launch only, so a note passes it as
is and a reader qualifies it by the noting process life (`INSTANCE`: host, pid,
start ticks). An id that crosses processes or nodes is a `key`: a P->D transfer
is key(producer IP, producer handshake port, transfer_id). P's handoff params
carry transfer_id to D and D echoes it in each write request (the port tells
apart producers sharing a host). transfer_id is the producer's seq.id, or on a
chunked or early handoff the string the request came with.

Kinds (readers store the number: never renumber one). a, b:
  REQ_ARRIVE     EngineCore (P head, D): seq.id, key(external request id)
  REQ_ADMIT      EngineCore: seq.id, num_tokens - num_cached_tokens, noted once
                 the blocks are allocated: the tokens past the cached prefix the
                 allocation kept, which can be shorter than the HBM hit. Not the
                 tokens its forwards compute: a P/D receive or an offload load
                 brings some in, and a replay or a refused load recomputes some
                 or all of that prefix. Noted again when an admission is taken
                 back or the request preempted: the last one ran
  PP_BATCH       P head: batch seq, rows (before the metadata goes to the stages)
  PP_STAGE_RECV  P stage k: batch seq, k
  PP_STAGE_DONE  P stage k: batch seq (its forward RPC answered: the forward is
                 launched, its GPU work done only where the RPC waited for the
                 sampled ids)
  RPC_ENQ        reserved (no site in this tree)
  RPC_DEQ        reserved (no site in this tree)
  PD_SUBMIT      P stage / pd-send: xfer key, ctp << 32 | blocks (write request
                 received; ctp: the consumer TP rank that sent it)
  PD_EXEC        P stage / pd-send: xfer key, ctp << 32 | blocks (a send worker
                 took it)
  PD_DONE        P stage / pd-send: xfer key, ctp << 32 | ok (written, write-done
                 sent)
  D_LANDED       D: seq.id, num_cached_tokens << 32 | prompt tokens (the cached
                 prefix of its own that the receive's allocation kept)
  D_FIRST        EngineCore: seq.id (first token; on the P head: the prefill's)
  PD_HANDOFF     P head: seq.id, xfer key (prefill done, handoff params built)
  D_RECV         D: xfer key, seq.id (blocks allocated for the receive; again
                 on a re-admission after preemption)
  PD_NOTIFY      reserved (no site in this tree)
  STATE_LOAD_*   worker: seq.id, -1 (a state tier load's codec returned; its GPU
                 writes may still be queued)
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
The batch seq is the number an armed PP head sends beside each batch with
requests (`PPStageTransport.batch_seq`, from 1); 0 while the head is not armed. It
is unique within one server launch only, like a `seq.id`.
"""

from __future__ import annotations

import contextlib
import os
import socket
import zlib

ON = False

REQ_ARRIVE = 1
REQ_ADMIT = 2
PP_BATCH = 3
PP_STAGE_RECV = 4
PP_STAGE_DONE = 5
RPC_ENQ = 6
RPC_DEQ = 7
PD_SUBMIT = 8
PD_EXEC = 9
PD_DONE = 10
D_LANDED = 11
D_FIRST = 12
PD_HANDOFF = 13
D_RECV = 14
PD_NOTIFY = 15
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
    RPC_ENQ: "rpc.enq",
    RPC_DEQ: "rpc.deq",
    PD_SUBMIT: "pd.submit",
    PD_EXEC: "pd.exec",
    PD_DONE: "pd.done",
    D_LANDED: "d.landed",
    D_FIRST: "d.first",
    PD_HANDOFF: "pd.handoff",
    D_RECV: "d.recv",
    PD_NOTIFY: "pd.notify",
    STATE_LOAD_OK: "state.load_ok",
    STATE_LOAD_FAILED: "state.load_failed",
    LOAD_JOINT_OK: "load.joint_ok",
    LOAD_JOINT_FAILED: "load.joint_failed",
    LOAD_ENGINE_OK: "load.engine_ok",
    LOAD_ENGINE_FAILED: "load.engine_failed",
    LOAD_IDENTITY_UNSUPPORTED: "load.identity_unsupported",
}

_sink = None


def note(kind: int, a: int = 0, b: int = 0) -> None:
    """One note through the armed sink; never raises."""
    with contextlib.suppress(Exception):  # disarmed, or the sink refused a / b
        _sink(kind, a or 0, b or 0)


def note_load(kind: int, completion) -> None:
    """A load terminal's note; `completion` is a `LoadOperationId` or a bare
    request id."""
    request_id = getattr(completion, "req_id", completion)
    if type(request_id) is not int or not -(1 << 63) <= request_id < 1 << 63:
        note(LOAD_IDENTITY_UNSUPPORTED, kind)
        return
    note(kind, request_id, getattr(completion, "generation", -1))


def note_worker_loads(output) -> None:
    """The load terminals this rank reports in `output` (a `KVConnectorOutput`)."""
    for completion in output.finished_loading:
        note_load(LOAD_JOINT_OK, completion)
    for completion in output.failed_loading:
        note_load(LOAD_JOINT_FAILED, completion)


def key(*parts) -> int:
    """A signed 64-bit id of `parts` (each as its str(), so 7 and "7" agree),
    the same in every process and run, unlike hash(); 0 if one cannot be made."""
    with contextlib.suppress(Exception):  # a part whose str() raises
        data = "\x1f".join(map(str, parts)).encode()
        k = zlib.crc32(data) << 32 | zlib.crc32(data[::-1])
        return k - (1 << 64) if k >> 63 else k
    return 0


def arm(sink) -> None:
    """From the profiler's hook: notes go to sink(kind, a, b) from now on."""
    global _sink, ON
    _sink = sink
    ON = True


def disarm() -> None:
    global _sink, ON
    ON = False
    _sink = None


def _start_ticks() -> int:
    """/proc/self/stat field 22: this process's start, in clock ticks."""
    try:
        with open("/proc/self/stat", "rb") as fh:
            raw = fh.read()
        return int(raw[raw.rindex(b")") + 2 :].split()[19])
    except (OSError, ValueError, IndexError):
        return 0


def _instance() -> int:
    return key(socket.gethostname(), os.getpid(), _start_ticks())


# This process life: host, pid and start ticks.
INSTANCE = _instance()


def _after_fork() -> None:
    # A forked child must not write into its parent's sink.
    global INSTANCE
    disarm()
    INSTANCE = _instance()


os.register_at_fork(after_in_child=_after_fork)
