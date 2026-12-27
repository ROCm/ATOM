# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cross-rank state for Muse mono decode: one rank's arena, every peer's arena
address, the device epoch word with its pinned host mirror, and the error
block.

The arena is one block of ``ARENA_BYTES`` uncached device memory per rank, its
address exchanged over HIP IPC with every TP peer. It is initialized once,
before the exchange: every byte 0xFF (the sentinel / reset word), then the
X / E / G arenas (SINK, STOP, EPOCH) zero, then the epoch word. After that
nothing on the host resets it: every launch leaves the S / P classes in their
sentinel state and the C slots monotone, so fallback layers, graph capture and
replay in between leave no dirty state.

``step_begin`` is one small Triton kernel on the current stream, once a mono
step before its first layer launch: the device word is set to ``epoch_next(e)``
and the same value is stored into a pinned host word (``read_epoch``). Captured
into a graph it advances on every replay, which Python cannot count; the
runner's epoch line (``runner.EpochLog``) reads the host word only. The arena
runs ``step_begin`` once at creation and puts the epoch back: Triton compiles
and loads the kernel on its first call, which a graph capture cannot do.

The error block is ``ERR_BYTES`` of pinned host memory mapped into the device:
a shared file registered with ``hipHostRegister``, zeroed at creation. A
watcher process (``ErrorBlock.start_watcher``, stdlib only) decodes and prints
the block when the process ends without closing the arena. Records carry
``s_memrealtime`` clocks, and clocks of different GPUs are never compared.
``python -I -B arena.py decode FILE...`` decodes kept blocks. After a STOP the
arena is dead until ``reinit``.

Everything but ``MuseArena`` / ``step_begin`` is host-only (no torch import at
module scope): the watcher runs this file as a script.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time
import weakref

logger = logging.getLogger("atom")

M32 = 0xFFFFFFFF
SENT = 0xFFFFFFFF  # reset / sentinel word; a C slot that never counts

# ====================================================================== arena layout
ARENA_NAMES = (
    "IN",
    "INP",
    "QP",
    "ATTO",
    "RTP",
    "PPP",
    "LOG",
    "GOI",
    "Z",
    "PP2",
    "R1A",
    "R1B",
    "ST1",
    "R2",
    "ST2",
    "XQ",
    "R3",
    "R4V",
    "R4SS",
    "R5",
    "ST5",
    "AG1",
    "AG5",
    "R1O",
    "SINK",
    "HINT",
    "EDONE",
    "STOP",
    "XDONE",
    "EPOCH",
)
ARENA_SIZES = (
    532480,
    532480,
    1179648,
    262144,
    131072,
    262144,
    16384,
    2048,
    262144,
    262144,
    262144,
    262144,
    16384,
    131072,
    16384,
    278528,
    524288,
    1048576,
    131072,
    262144,
    16384,
    278528,
    147456,
    3383296,
    266240,
    2048,
    8192,
    1024,
    4096,
    4096,
)
# lifecycle class: S sentinel mailbox, P reader reset, F rewritten every layer,
# C monotone slots, G epoch, X write-only, E STOP, D flag+data
ARENA_CLASSES = "SSSSSSSSSS" "SSSSSFPSSS" "SSSDXCCECG"
CLASS_CODE = {
    "S": 0,
    "P": 1,
    "F": 2,
    "C": 3,
    "G": 4,
    "X": 5,
    "E": 6,
    "D": 7,
}  # lifecycle class codes
PAGE = 4096


def _offsets(sizes):
    out, o = [], 0
    for s in sizes:
        out.append(o)
        o += -(-s // PAGE) * PAGE
    return tuple(out), o


ARENA_OFFSETS, ARENA_BYTES = _offsets(ARENA_SIZES)  # arena offsets and total bytes
IDX = {n: i for i, n in enumerate(ARENA_NAMES)}
STOP_OFF, STOP_BYTES = ARENA_OFFSETS[IDX["STOP"]], ARENA_SIZES[IDX["STOP"]]
STOP_LINE_BYTES, NXCD = 128, 8
XDONE_OFF, XDONE_SLOTS = ARENA_OFFSETS[IDX["XDONE"]], 32
EPOCH_WORD_OFF = 0
EPOCH_OFF = ARENA_OFFSETS[IDX["EPOCH"]] + EPOCH_WORD_OFF
NLAYER = 62
assert (STOP_OFF, XDONE_OFF, EPOCH_OFF, ARENA_BYTES) == (
    10481664,
    10485760,
    10489856,
    10493952,
)

# ====================================================================== epoch / tag / slot values
EPOCH_SKIP_LOW16 = 0xFFFF
TICK_HZ = 100_000_000  # s_memrealtime
DL_TICKS = 1_000_000_000  # every wait: 10 s from its first check
DL_MARGIN = (
    100_000_000  # + 1 s for a wait on the same CTA's waves, + 2 s for the D-waves
)


def epoch_next(e: int) -> int:
    """muse_epoch_next: + 1, and + 1 again where the low 16 bits would be 0xFFFF (modulo 2^32)."""
    e &= M32
    return (e + 2) & M32 if ((e + 1) & 0xFFFF) == EPOCH_SKIP_LOW16 else (e + 1) & M32


def tag24(e: int, l: int) -> int:
    """PAIR8 tag of layer ``l`` at epoch ``e`` (equality only)."""
    return ((e & 0xFFFF) << 8) | ((l + 1) & 0xFF)


def mono(e: int, l: int) -> int:
    """C-class slot value of layer ``l`` at epoch ``e`` (compared modulo 2^32: ``mge``)."""
    return ((e << 6) | ((l + 1) & 63)) & M32


def mge(s: int, want: int) -> bool:
    """A C slot holding ``s`` has reached ``want``; SENT never counts."""
    return s != SENT and ((s - want) & M32) < 0x80000000


def check_epoch0(e: int) -> int:
    if not 0 <= e <= M32 or (e & 0xFFFF) == EPOCH_SKIP_LOW16:
        raise ValueError(f"epoch {e:#x}: a u32 whose low 16 bits are not 0xFFFF")
    return e


def fill_plan() -> list[tuple[int, int, int]]:
    """The creation-time init as (offset, bytes, byte) fills in order: everything 0xFF, then the X / E / G arenas 0. The epoch word is written after these."""
    plan = [(0, ARENA_BYTES, 0xFF)]
    for i, k in enumerate(ARENA_CLASSES):
        if k in "XEG":
            plan.append((ARENA_OFFSETS[i], ARENA_SIZES[i], 0x00))
    return plan


def scan_image(img, epoch=None, xdone_layer=None, prev_c=None) -> dict:
    """The exit invariants of one rank's arena image (uint8 numpy array of ``ARENA_BYTES``): S / P all sentinel and the 4 KiB pads untouched; C words SENT or mono(e', l') with 1 <= l' + 1 <= 62, none from after mono(epoch, 61), none gone back since ``prev_c`` (the previous scan's ``c``); XDONE[0..31] = mono(epoch, ``xdone_layer``) (the last layer of the last mono launch) and nothing past slot 31; EPOCH word = ``epoch``, the rest 0; STOP 0. Returns ok, fails, info (per arena), c (this scan's C words)."""
    import numpy as np

    fails, info, cnow = [], {}, {}
    top = mono(epoch, NLAYER - 1) if epoch is not None else None
    for i, n in enumerate(ARENA_NAMES):
        o, s, k = ARENA_OFFSETS[i], ARENA_SIZES[i], ARENA_CLASSES[i]
        b = img[o : o + s]
        pad = img[o + s : o + -(-s // PAGE) * PAGE]
        if pad.size and (pad != 0xFF).any():
            fails.append(f"{n}: {int((pad != 0xFF).sum())} B of its 4 KiB pad written")
        if k in "SP":
            nz = np.nonzero(b != 0xFF)[0]
            if nz.size:
                fails.append(
                    f"{n} ({k}): {nz.size} B not sentinel at exit, first at +{int(nz[0])} (0x{int(b[nz[0]]):02x})"
                )
        elif k == "F":
            info[n] = {"non_sentinel_words": int((b.view(np.uint32) != SENT).sum())}
        elif k == "D":
            w = b[:4096].view(np.uint32)
            cnow[n] = w.copy()
            wr = w != SENT
            info[n] = {"written": int(wr.sum())}
        elif k == "C":
            w = b.view(np.uint32)
            cnow[n] = w.copy()
            wr = w != SENT
            lo = w & 63
            nbad = int((wr & ((lo == 0) | (lo > NLAYER))).sum())
            if nbad:
                fails.append(f"{n} (C): {nbad} words neither SENT nor mono(e, l)")
            if top is not None:
                d = (w - np.uint32(top)).astype(np.uint32)
                nfut = int((wr & (d != 0) & (d < 0x80000000)).sum())
                if nfut:
                    fails.append(
                        f"{n} (C): {nfut} words from after mono({epoch:#x}, {NLAYER - 1})"
                    )
            if prev_c is not None and n in prev_c:
                pw = prev_c[n]
                was = pw != SENT
                d = (w - pw).astype(np.uint32)
                nback = int((was & ((~wr) | (d >= 0x80000000))).sum())
                if nback:
                    fails.append(
                        f"{n} (C): {nback} words went back since the previous scan"
                    )
            info[n] = {"written": int(wr.sum())}
            if n == "XDONE" and xdone_layer is not None and epoch is not None:
                want = mono(epoch, xdone_layer)
                bad = np.nonzero(w[:XDONE_SLOTS] != want)[0]
                if bad.size:
                    fails.append(
                        f"XDONE[0..31] != mono({epoch:#x}, {xdone_layer}) = {want:#010x} "
                        f"(slot {int(bad[0])}: {int(w[bad[0]]):#010x})"
                    )
                if (w[XDONE_SLOTS:] != SENT).any():
                    fails.append("XDONE: words past slot 31 written")
        elif k == "G":
            w = b.view(np.uint32)
            if epoch is not None and int(w[0]) != epoch:
                fails.append(f"EPOCH word {int(w[0]):#x} != {epoch:#x}")
            if w[1:].any():
                fails.append("EPOCH: reserved words not 0")
        elif k == "E" and b.any():
            fails.append(f"{n} (E): {int((b != 0).sum())} B set (a STOP was sent)")
    return {"ok": not fails, "fails": fails, "info": info, "c": cnow}


# ====================================================================== error block
NCTA = 256
ERR_REC_WORDS, ERR_REC_PER_CTA, ERR_STATUS_WORD = 16, 12, 11
ERR_BYTES = NCTA * ERR_REC_PER_CTA * ERR_REC_WORDS * 4  # 196,608
MIRROR_OFF = (
    ERR_BYTES  # the epoch mirror: u32 at the start of the page after the records
)
HOST_BLOCK_BYTES = ERR_BYTES + PAGE
REC_FIELDS = (
    "rank",
    "cta",
    "wave",
    "lane",
    "l",
    "id",
    "phase",
    "last",
    "expected",
    "now_lo",
    "now_hi",
    "status",
)
ST_NAMES = {
    1: "DL_GO",
    2: "DL_RING",
    3: "DL_ARR",
    4: "DL_BAR",
    5: "ABORT",
    6: "DL_PREP",
    7: "DL_PRPH",
    8: "DL_OUT",
    9: "DL_X",
    24: "DL_EDGE",
    25: "DL_Q0",
    26: "DL_HREADY",
    27: "DL_R3",
    28: "DL_FIN",
    29: "DL_TEAM",
    30: "DL_IGO",
    31: "DL_XQ",
    32: "DL_D",
    33: "STOP",
    34: "BAD",
    35: "OFFSET",
}
ST_STOP, ST_BAD = 33, 34
# the wait / round a record names
ID_NAMES = {
    1: "E1",
    2: "E2",
    3: "E3",
    4: "E4",
    5: "E5",
    6: "E7A",
    7: "E7H",
    8: "RT",
    9: "PL",
    10: "GOI",
    11: "XQ",
    12: "R3",
    13: "HREADY",
    16: "R1A",
    17: "R1B",
    18: "R2",
    19: "R5",
    20: "FIN",
    21: "FINW",
    22: "EDW",
    23: "TEAM",
    24: "IGO",
    25: "RING",
    26: "DWAVE",
    27: "PING",
    30: "STOP",
    31: "CFG",
    32: "XDONE",
}
ID_RANGES = (
    (64, "K1"),
    (72, "K2"),
    (80, "K3"),
    (88, "K4"),
    (96, "K5"),
    (104, "K6"),
    (112, "K7"),
    (120, "K8"),
    (128, "K10"),
)
BAD_BITS = {
    12: "l0/nl",
    13: "nrank",
    14: "rank",
    15: "route stub S/P/G",
    16: "grid",
    17: "kv_bytes",
    19: "abi",
    20: "layer type",
}


def id_name(i: int) -> str:
    if i in ID_NAMES:
        return ID_NAMES[i]
    for lo, seg in ID_RANGES:
        if lo <= i < lo + 8:
            return f"{seg}.{i - lo}"
    return str(i)


def decode_records(buf) -> list[dict]:
    """Every record of one rank's error block (``ERR_BYTES`` bytes-like): those whose status word is not 0."""
    mv = memoryview(buf)[:ERR_BYTES]
    if mv.nbytes != ERR_BYTES:
        raise ValueError(f"an error block is {ERR_BYTES} B, got {mv.nbytes}")
    words = mv.cast("B").cast("I")
    out = []
    for slot in range(NCTA * ERR_REC_PER_CTA):
        b = slot * ERR_REC_WORDS
        st = words[b + ERR_STATUS_WORD]
        if not st:
            continue
        r = {k: int(words[b + j]) for j, k in enumerate(REC_FIELDS)}
        r["slot_cta"], r["slot_wave"] = divmod(slot, ERR_REC_PER_CTA)
        r["now"] = r["now_lo"] | (r["now_hi"] << 32)
        r["st"] = ST_NAMES.get(st, str(st))
        r["wait"] = id_name(r["id"])
        r["slot_ok"] = r["cta"] == r["slot_cta"] and r["wave"] == r["slot_wave"]
        r["tail_zero"] = not any(words[b + 12 : b + 16])
        out.append(r)
    return out


def _one_clock(records: list[dict]) -> None:
    """Records of one rank only: s_memrealtime counters of different GPUs are not one timeline. (An entry-check
    record's rank field is the refused launch's, so it is not counted.)"""
    ranks = {r["rank"] for r in records if r["status"] != ST_BAD}
    if len(ranks) > 1:
        raise ValueError(
            f"records of ranks {sorted(ranks)}: the clocks of different GPUs are not compared "
            "(judge each rank on its own: rank_origin / first_failers)"
        )


def root_cause(records: list[dict]) -> dict | None:
    """One rank's block, on its own clock: its earliest record that is not a STOP echo; with only STOP echoes (the
    wave that timed out is on another rank) the earliest of those. Records of several ranks are refused
    (``first_failers`` compares ranks)."""
    if not records:
        return None
    _one_clock(records)
    first = [r for r in records if r["status"] != ST_STOP] or records
    return min(first, key=lambda r: r["now"])


def rank_origin(records: list[dict]) -> dict:
    """One rank's block, on its own clock: ``first`` its earliest record that is not a STOP echo (None: none),
    ``first_stop`` its earliest STOP echo (None: none), ``own`` whether ``first`` precedes ``first_stop`` (or
    there is no STOP echo) -- the rank failed before a peer's STOP reached it."""
    _one_clock(records)
    nonstop = [r for r in records if r["status"] != ST_STOP]
    stops = [r for r in records if r["status"] == ST_STOP]
    first = min(nonstop, key=lambda r: r["now"]) if nonstop else None
    first_stop = min(stops, key=lambda r: r["now"]) if stops else None
    own = first is not None and (first_stop is None or first["now"] < first_stop["now"])
    return {"first": first, "first_stop": first_stop, "own": own}


def first_failers(blocks) -> list[int]:
    """The ranks whose block shows they failed on their own (``rank_origin``), from ``{rank: records}`` or a list
    of records indexed by rank. Each rank is judged on its own clock; no two ranks' clocks are compared, so
    several ranks can qualify (each timed out before any STOP reached it) and none orders them.
    """
    try:
        items = blocks.items()
    except AttributeError:
        items = enumerate(blocks)
    return sorted(r for r, recs in items if recs and rank_origin(recs)["own"])


def format_record(r: dict) -> str:
    head = (
        f"rank {r['rank']} CTA {r['cta']} w{r['wave']} lane {r['lane']} layer {r['l']}"
    )
    if r["status"] == ST_STOP:
        s = f"{head}: saw STOP ({r['last']:#x}) in wait {r['wait']}"
    elif r["status"] == ST_BAD:
        bits = ",".join(
            BAD_BITS.get(b, str(b)) for b in range(32) if r["last"] >> b & 1
        )
        s = f"{head}: launch refused by the entry check ({bits})"
    else:
        s = (
            f"{head}: wait {r['wait']} (id {r['id']}) passed its deadline ({r['st']}), phase {r['phase']}, "
            f"last {r['last']:#010x}, expected {r['expected']:#010x}"
        )
    s += f", clock {r['now']}"
    if not r["slot_ok"] or not r["tail_zero"]:
        s += " [slot / tail mismatch]"
    return s


def summarize(records: list[dict], limit: int = 16) -> list[str]:
    """Lines for a log of one rank's block: how the error started on this rank (``rank_origin``), then up to
    ``limit`` records in clock order."""
    if not records:
        return ["no error records"]
    o = rank_origin(records)
    nstop = sum(1 for r in records if r["status"] == ST_STOP)
    n = f"({len(records)} records, {nstop} STOP echoes)"
    if o["own"]:
        head = f"failed on this rank before any STOP reached it: {format_record(o['first'])} {n}"
    elif o["first"] is not None:
        head = (
            f"a peer's STOP reached this rank first ({format_record(o['first_stop'])}); its earliest own record "
            f"came after it: {format_record(o['first'])} {n}"
        )
    else:
        head = f"STOP echoes only: the error started on another rank; first: {format_record(o['first_stop'])} {n}"
    lines = [head]
    for r in sorted(records, key=lambda r: r["now"])[:limit]:
        lines.append("  " + format_record(r))
    if len(records) > limit:
        lines.append(f"  ... {len(records) - limit} more")
    return lines


def read_block_file(path) -> tuple[list[dict], int | None]:
    """(records, epoch mirror or None) of a kept error-block file."""
    with open(path, "rb") as f:
        data = f.read()
    recs = decode_records(data[:ERR_BYTES]) if len(data) >= ERR_BYTES else []
    mirror = (
        struct.unpack_from("<I", data, MIRROR_OFF)[0]
        if len(data) >= MIRROR_OFF + 4
        else None
    )
    return recs, mirror


class _HostApi:
    """hipHostRegister / hipHostGetDevicePointer / hipHostUnregister through ctypes on the HIP runtime torch
    uses (``atom.mono.runtime.hip_ipc``); the CPU tests pass a fake with the same methods.
    """

    REGISTER_PORTABLE, REGISTER_MAPPED = 0x1, 0x2

    def __init__(self, lib=None):
        if lib is None:
            from atom.mono.runtime.hip_ipc import load_runtime

            lib = load_runtime()
        self.lib = lib
        vp, ui, sz = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        lib.hipHostRegister.restype, lib.hipHostRegister.argtypes = ctypes.c_int, [
            vp,
            sz,
            ui,
        ]
        lib.hipHostGetDevicePointer.restype = ctypes.c_int
        lib.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(vp), vp, ui]
        lib.hipHostUnregister.restype, lib.hipHostUnregister.argtypes = ctypes.c_int, [
            vp
        ]
        lib.hipGetErrorString.restype, lib.hipGetErrorString.argtypes = (
            ctypes.c_char_p,
            [ctypes.c_int],
        )

    def _check(self, rc: int, what: str) -> None:
        if rc:
            text = self.lib.hipGetErrorString(rc)
            raise RuntimeError(
                f"{what} failed: {(text or b'?').decode(errors='replace')} ({rc})"
            )

    def register(self, host: int, nbytes: int) -> int:
        """Pin ``nbytes`` at ``host`` (mapped, portable) and return its device address."""
        self._check(
            self.lib.hipHostRegister(
                ctypes.c_void_p(host),
                nbytes,
                self.REGISTER_MAPPED | self.REGISTER_PORTABLE,
            ),
            "hipHostRegister",
        )
        d = ctypes.c_void_p()
        rc = self.lib.hipHostGetDevicePointer(ctypes.byref(d), ctypes.c_void_p(host), 0)
        if rc or not d.value:
            self.lib.hipHostUnregister(ctypes.c_void_p(host))
            self._check(rc or -1, "hipHostGetDevicePointer")
        return int(d.value)

    def unregister(self, host: int) -> None:
        self._check(
            self.lib.hipHostUnregister(ctypes.c_void_p(host)), "hipHostUnregister"
        )


def _block_dir() -> str:
    d = "/dev/shm"
    return d if os.path.isdir(d) and os.access(d, os.W_OK) else tempfile.gettempdir()


# error blocks with a running watcher: a child forked without exec inherits every fd, the watcher pipe's write end
# too, and while any process holds that the watcher does not see this one end -- the child drops its copy
_WATCHED = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for b in list(_WATCHED):
        b._forked()


try:
    os.register_at_fork(after_in_child=_after_fork_in_child)
except AttributeError:
    pass


class ErrorBlock:
    """One rank's error block and epoch mirror: ``HOST_BLOCK_BYTES`` of a file mapped shared (records at 0, the
    mirror word at ``MIRROR_OFF``), zeroed, registered as pinned mapped host memory (``host``: a ``_HostApi``;
    ``False`` = not registered, the CPU tests' decode path). ``device_ptr`` is ``MuseArgs.err``.
    """

    def __init__(self, rank: int, *, path=None, directory=None, host=None):
        self.rank = rank
        self.path = (
            str(path)
            if path is not None
            else os.path.join(
                directory or _block_dir(),
                f"muse_mono_err_r{rank}_p{os.getpid()}_{time.time_ns()}.bin",
            )
        )
        self.device_ptr = 0
        self._host_api, self._host, self._watch, self._watch_w = None, 0, None, None
        self.closed = False
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, HOST_BLOCK_BYTES)
            self._mm = mmap.mmap(
                fd, HOST_BLOCK_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
            )
        except BaseException:
            os.close(fd)
            os.unlink(self.path)
            raise
        os.close(fd)
        try:
            nohugepage = mmap.MADV_NOHUGEPAGE
        except AttributeError:
            pass
        else:
            # registered host pages that khugepaged collapses (moves) evict the process's GPU queues (userptr
            # MMU notifier); the block never takes part in one
            self._mm.madvise(nohugepage)
        self._mm[:] = bytes(HOST_BLOCK_BYTES)
        self._anchor = (ctypes.c_char * HOST_BLOCK_BYTES).from_buffer(self._mm)
        if host is not False:
            try:
                self._host_api = host if host is not None else _HostApi()
                self._host = ctypes.addressof(self._anchor)
                self.device_ptr = self._host_api.register(self._host, HOST_BLOCK_BYTES)
            except BaseException:
                self._host = 0
                self._release(remove=True)
                raise

    @property
    def mirror_device_ptr(self) -> int:
        """Device address of the epoch mirror word (step_begin's second store)."""
        return self.device_ptr + MIRROR_OFF

    def mirror(self) -> int:
        """The epoch mirror (host read; no GPU call)."""
        return struct.unpack_from("<I", self._mm, MIRROR_OFF)[0]

    def set_mirror(self, e: int) -> None:
        struct.pack_into("<I", self._mm, MIRROR_OFF, e & M32)

    def records(self) -> list[dict]:
        return decode_records(self._mm[:ERR_BYTES])

    def clear(self) -> None:
        """Zero the records. Only where no kernel of this rank can still write (after a device sync)."""
        self._mm[:ERR_BYTES] = bytes(ERR_BYTES)

    def start_watcher(self) -> None:
        """The process that decodes and prints this block if this process ends without ``close`` (e.g. after a
        trap): ``python -I -B arena.py watch`` (stdlib only), in its own session, reading a pipe only this process
        can write (not inherited across exec; a child forked without exec closes its copy at once); idempotent.
        """
        if self._watch is not None or self.closed:
            return
        r, w = os.pipe()
        try:
            self._watch = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    os.path.abspath(__file__),
                    "watch",
                    "--file",
                    self.path,
                    "--rank",
                    str(self.rank),
                    "--pid",
                    str(os.getpid()),
                    "--fd",
                    str(r),
                ],
                pass_fds=(r,),
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except BaseException:
            os.close(w)
            raise
        finally:
            os.close(r)
        self._watch_w = w
        _WATCHED.add(self)

    def _forked(self) -> None:
        """In a child forked from the owner (``os.register_at_fork``): drop the watcher pipe's write end; the
        block stays the owner's (the child never unregisters, removes or stops anything).
        """
        if self._watch_w is not None:
            try:
                os.close(self._watch_w)
            except OSError:
                pass
        self._watch_w = self._watch = None
        self._host = 0
        self.closed = True

    def _stop_watcher(self) -> None:
        _WATCHED.discard(self)
        if self._watch_w is not None:
            try:
                os.write(self._watch_w, b"clean\n")
            except OSError:
                pass
            os.close(self._watch_w)
            self._watch_w = None
        if self._watch is not None:
            try:
                self._watch.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._watch.kill()  # our own child, by PID
                self._watch.wait()
            self._watch = None

    def _release(self, remove: bool) -> None:
        if self._host:
            self._host_api.unregister(self._host)
            self._host = 0
        self.device_ptr = 0
        self._anchor = None
        self._mm.close()
        if remove:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass

    def close(self) -> list[dict]:
        """Unregister and unmap (only once no kernel of this rank can write it). The file is removed when it
        holds no record, else kept and its records logged. Returns the records."""
        if self.closed:
            return []
        recs = self.records()
        self._stop_watcher()
        self._release(remove=not recs)
        self.closed = True
        if recs:
            for line in summarize(recs):
                logger.error(
                    "muse_mono rank %d error block %s: %s", self.rank, self.path, line
                )
        return recs


# ====================================================================== the device side (torch / Triton)
tl = None  # triton.language, bound when the step_begin kernel is first built (the watcher never imports Triton)
_STEP_BEGIN = None


def _muse_step_begin(epoch_ptr, mirror_ptr):
    # Advance the epoch in the device word and mirror it to the host word with
    # system-scope atomics (the word sits in uncached memory)
    e = tl.atomic_load(epoch_ptr, sem="relaxed", scope="sys")
    n = e + 1
    n = tl.where((n & 0xFFFF) == 0xFFFF, e + 2, n)
    tl.atomic_store(epoch_ptr, n, sem="relaxed", scope="sys")
    tl.atomic_store(mirror_ptr, n, sem="relaxed", scope="sys")


def step_begin_kernel():
    global tl, _STEP_BEGIN
    if _STEP_BEGIN is None:
        import triton
        import triton.language

        tl = triton.language
        _STEP_BEGIN = triton.jit(_muse_step_begin)
    return _STEP_BEGIN


class _RawPtr:
    """A Triton pointer argument at a raw device address (the host mirror's mapping)."""

    def __init__(self, ptr: int, dtype):
        self._ptr, self.dtype = int(ptr), dtype

    def data_ptr(self) -> int:
        return self._ptr


class TorchArenaMemory:
    """The arena's device memory: uncached, never freed (``atom.mono.runtime.uncached``); fills, the epoch write
    and ``step_begin`` on the current stream; then a device sync."""

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self._sb = (
            {}
        )  # (arena address, offset, mirror address) -> step_begin's two pointer arguments

    def step_begin(self, buf, off: int, mirror_ptr: int) -> None:
        """``muse_epoch_next`` of the u32 at ``buf[off]``, the result stored there and at ``mirror_ptr`` (a device
        address: the pinned host mirror's mapping): one Triton kernel on the current stream (module doc).
        """
        key = (int(buf.data_ptr()), off, int(mirror_ptr))
        a = self._sb.get(key)
        if a is None:
            a = self._sb[key] = (
                buf[off : off + 4].view(self.torch.int32),
                _RawPtr(mirror_ptr, self.torch.int32),
            )
        step_begin_kernel()[(1,)](*a, num_warps=1)

    def alloc(self, nbytes: int):
        from atom.mono.runtime.uncached import uncached_bytes

        return uncached_bytes(nbytes, self.device)

    def address(self, buf) -> int:
        return int(buf.data_ptr())

    def fill(self, buf, off: int, n: int, byte: int) -> None:
        buf[off : off + n].fill_(byte)

    def write_u32(self, buf, off: int, v: int) -> None:
        v &= M32
        buf[off : off + 4].view(self.torch.int32).fill_(
            v - (1 << 32) if v >= 1 << 31 else v
        )

    def read(self, buf, off: int, n: int) -> bytes:
        return buf[off : off + n].cpu().numpy().tobytes()

    def image(self, buf):
        return buf.cpu().numpy()

    def sync(self) -> None:
        self.torch.cuda.synchronize(self.device)


def _peer_view(make_local, rank, nrank, group, what):
    from atom.mono.runtime.peer_memory import PeerView

    return PeerView(make_local, rank, nrank, group, what)


class MuseArena:
    """One TP rank's arena (module doc). Collective over ``group`` (every rank must construct it, in the same
    order as the other collectives; a failure on any rank raises ``MonoUnsupported`` on all of them -- through
    ``PeerView``'s agreement -- when ``nrank`` > 1). ``nrank`` 1 is the loopback form (every ``arena_peer`` is
    the local arena). ``memory`` / ``host`` / ``peer_view`` are the device, host-registration and exchange
    backends (the CPU tests pass fakes)."""

    def __init__(
        self,
        rank: int,
        nrank: int,
        group=None,
        *,
        device=None,
        epoch0: int = 0,
        err_path=None,
        err_dir=None,
        watcher: bool = True,
        memory=None,
        host=None,
        peer_view=None,
    ):
        if nrank not in (1, 8) or not 0 <= rank < nrank:
            raise ValueError(
                f"rank {rank} of {nrank}: muse_mono runs TP8 (or the nrank 1 loopback)"
            )
        self.rank, self.nrank, self.group = rank, nrank, group
        self.epoch0 = check_epoch0(epoch0)
        self.memory = (
            memory
            if memory is not None
            else TorchArenaMemory(device if device is not None else "cuda")
        )
        self.err = None
        self._buf = None
        self.local_ptr = 0
        self.closed = False

        def make_local() -> int:
            self.err = ErrorBlock(rank, path=err_path, directory=err_dir, host=host)
            self._buf = self.memory.alloc(ARENA_BYTES)
            self.local_ptr = self.memory.address(self._buf)
            self._init(self.epoch0)
            self._first_step_begin()
            if watcher:
                self.err.start_watcher()
            return self.local_ptr

        try:
            self.peers = (peer_view or _peer_view)(
                make_local, rank, nrank, group, "muse_mono arena"
            )
            addrs = self.peers.addresses
            try:
                addrs = addrs.tolist()
            except AttributeError:
                pass
            addrs = [int(a) for a in addrs]
            if len(addrs) != nrank or addrs[rank] != self.local_ptr:
                raise RuntimeError(
                    f"peer table {addrs} for rank {rank} of {nrank} (local {self.local_ptr:#x})"
                )
        except BaseException:
            if self.err is not None and not self.err.closed:
                self.err.close()
            raise
        self.peer_ptrs = tuple(addrs) if nrank > 1 else (self.local_ptr,) * 8
        logger.info(
            "muse_mono arena: rank %d of %d, %d B uncached at %#x, epoch %#x, error block %s (device %#x)",
            rank,
            nrank,
            ARENA_BYTES,
            self.local_ptr,
            self.epoch0,
            self.err.path,
            self.err.device_ptr,
        )

    # ---------------------------------------------------------------- init (creation, reinit)
    def _init(self, epoch: int) -> None:
        for o, n, b in fill_plan():
            self.memory.fill(self._buf, o, n, b)
        self.memory.write_u32(self._buf, EPOCH_OFF, epoch)
        self.err.set_mirror(epoch)
        self.memory.sync()

    def _first_step_begin(self) -> None:
        """At creation, before any peer can see the arena: one ``step_begin`` (Triton compiles and loads its kernel
        on the first call, which a graph capture cannot do), checked -- device word and mirror both
        ``epoch_next(epoch0)`` -- then ``epoch0`` put back into both."""
        e0, want = self.epoch0, epoch_next(self.epoch0)
        self.memory.step_begin(self._buf, EPOCH_OFF, self.err.mirror_device_ptr)
        self.memory.sync()
        got = (self.device_epoch(), self.err.mirror())
        if got != (want, want):
            raise RuntimeError(
                f"muse_mono arena: step_begin from epoch {e0:#x} left the device word at {got[0]:#x} "
                f"and the mirror at {got[1]:#x}, not {want:#x}"
            )
        self.memory.write_u32(self._buf, EPOCH_OFF, e0)
        self.err.set_mirror(e0)
        self.memory.sync()

    def _barrier(self) -> None:
        if self.nrank > 1:
            import torch.distributed as dist

            dist.barrier(group=self.group)

    def reinit(self, epoch: int | None = None) -> None:
        """After a STOP or between runs: collective. Every rank syncs its device, then all re-run the creation init (epoch: the given one, else the current mirror) and clear their error blocks, then all meet again -- no rank launches into a peer still being reset."""
        e = check_epoch0(self.err.mirror() if epoch is None else epoch)
        self.memory.sync()
        self._barrier()
        self._init(e)
        self.err.clear()
        self._barrier()

    # ---------------------------------------------------------------- kernel view
    @property
    def epoch_ptr(self) -> int:
        """``MuseArgs.epoch``: the device epoch word."""
        return self.local_ptr + EPOCH_OFF

    def fill_args(self, a):
        """Set ``a``'s (an ``abi.MuseArgs``) rank, nrank, epoch, err, arena_local and arena_peer."""
        a.rank, a.nrank = self.rank, self.nrank
        a.epoch, a.err, a.arena_local = (
            self.epoch_ptr,
            self.err.device_ptr,
            self.local_ptr,
        )
        for g in range(8):
            a.arena_peer[g] = self.peer_ptrs[g]
        return a

    def step_begin(self) -> None:
        """Advance the device epoch on the current stream (graph-capturable: the kernel was built at creation;
        module doc)."""
        self.memory.step_begin(self._buf, EPOCH_OFF, self.err.mirror_device_ptr)

    # ---------------------------------------------------------------- host reads
    def read_epoch(self) -> int:
        """The epoch mirror (host memory; the epoch line's ``read``)."""
        return self.err.mirror()

    def records(self) -> list[dict]:
        return self.err.records()

    def device_epoch(self) -> int:
        """The device word (a device read: syncs)."""
        return struct.unpack("<I", self.memory.read(self._buf, EPOCH_OFF, 4))[0]

    def stop_seen(self) -> bool:
        """Any STOP line set (a device read; only where no kernel of this rank runs)."""
        return any(self.memory.read(self._buf, STOP_OFF, STOP_BYTES))

    def snapshot(self):
        """The whole arena as a uint8 numpy array (syncs)."""
        return self.memory.image(self._buf)

    # ---------------------------------------------------------------- teardown
    def close(self) -> list[dict]:
        """Collective: sync, close the peer mappings (``PeerView.close``: barrier first), unregister and drop
        the error block (kept on disk when it holds records). The device memory stays (never freed).
        """
        if self.closed:
            return []
        self.closed = True
        self.memory.sync()
        self.peers.close()
        return self.err.close()


# ====================================================================== CLI: watch / decode (stdlib only)
def _watch(a) -> int:
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = b""
    try:
        while True:
            chunk = os.read(a.fd, 256)
            if not chunk:
                break
            data += chunk
    except OSError:
        pass
    if b"clean" in data:
        return 0
    try:
        recs, mirror = read_block_file(a.file)
    except OSError as e:
        print(
            f"muse_mono rank {a.rank}: process {a.pid} ended; error block {a.file} unreadable: {e}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    if not recs:
        try:
            os.unlink(a.file)
        except OSError:
            pass
        return 0
    lines = [
        (
            f"muse_mono rank {a.rank}: process {a.pid} ended with an open arena at epoch "
            f"{mirror if mirror is None else hex(mirror)}; error block kept at {a.file}"
        )
    ]
    try:
        body = summarize(recs)
    except (KeyError, TypeError, ValueError) as e:
        body = [f"({len(recs)} records; summary failed: {e})"] + [
            format_record(r) for r in recs[:16]
        ]
    lines += [f"muse_mono rank {a.rank}: {x}" for x in body]
    text = "\n".join(lines)
    print(text, file=sys.stderr, flush=True)
    try:
        with open(a.file + ".txt", "w") as f:
            f.write(text + "\n")
    except OSError:
        pass
    return 0


def _decode(a) -> int:
    blocks, rc = [], 0
    for p in a.files:
        try:
            recs, mirror = read_block_file(p)
        except OSError as e:
            print(f"{p}: {e}")
            rc = 1
            continue
        print(
            f"{p}: epoch mirror {mirror if mirror is None else hex(mirror)}, {len(recs)} records"
        )
        for x in summarize(recs, a.limit):
            print("  " + x)
        blocks.append((p, recs))
    if len(blocks) > 1:
        own = [
            p
            for i, (p, _) in enumerate(blocks)
            if i in first_failers([r for _, r in blocks])
        ]
        print(
            f"blocks whose rank failed on its own (each on its own clock; the clocks of different GPUs are not "
            f"compared): {', '.join(own) if own else 'none'}"
        )
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arena.py", description="muse_mono error blocks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--file", required=True)
    w.add_argument("--rank", type=int, required=True)
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--fd", type=int, required=True)
    d = sub.add_parser("decode")
    d.add_argument("files", nargs="+")
    d.add_argument("--limit", type=int, default=16)
    a = ap.parse_args(argv)
    return _watch(a) if a.cmd == "watch" else _decode(a)


if __name__ == "__main__":
    raise SystemExit(main())
