# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ctypes mirrors of the kernel argument structures and host-visible constants
for Muse mono decode: ``MuseArgs``, ``MuseRouteStub``, ``MuseLayerParams`` and
``MuseFwd``, plus the arena table, epoch / tag helpers, deadlines and the
error-block record layout.

``ABI_VERSION`` goes into ``MuseArgs.abi`` and ``MuseLayerParams.abi``; the
kernels check it at entry. Pointers are ``c_void_p``: the host stores device
addresses (ints) in them. The ``static constexpr`` members of ``MuseArgs`` are
compile-time constants, not kernarg, and have no mirror here.
"""

from __future__ import annotations

import ctypes
from typing import NamedTuple

ABI_VERSION = 2  # MUSE_ABI_VERSION
CONTRACT_VERSION = 3  # MUSE_CONTRACT_VERSION

# geometry (MUSE_*)
NCTA, NTHR = 256, 768
NLAYER, NTOK, HIDDEN, NRANK = 62, 8, 8192, 8
LT_SWA, LT_FULL = 0, 1
NL_MAX_SWA3, NL_MAX_FULL = 3, 1  # layers a launch of k_muse_swa3 / k_muse_full
TAP_LAYERS = (
    1,
    16,
    30,
    44,
    59,
)  # MUSE_TAP_LAYERS: taps[i] is layer TAP_LAYERS[i]'s exit

KERNEL_SWA3 = "k_muse_swa3"
KERNEL_FULL = "k_muse_full"
KERNEL_ALL60 = "k_muse_all60"

# MuseLayerParams.seg: the segments' slot blocks
MLP_S1, MLP_S2, MLP_S3, MLP_S4R, MLP_S4P, MLP_S5U, MLP_S5D, MLP_S6, MLP_PF = range(9)
MLP_NBLK = 9
MLP_SLOTS = 8  # u64 slots a block

# ---------------------------------------------------------------- arena layout
# one per rank; every arena starts on a 4 KiB boundary (aoff); classes:
# S sentinel mailbox, P reader-reset, F per-layer, C monotonic slots, G epoch,
# X written / never read back, E STOP
ARENAS = (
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
NOFF = len(ARENAS)  # number of arenas in the production layout
OFF = {name: i for i, name in enumerate(ARENAS)}  # OFF_<name>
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
LC_S, LC_P, LC_F, LC_C, LC_G, LC_X, LC_E, LC_D = range(8)
CLASS_LETTERS = "SPFCGXED"  # LC_* -> letter
ARENA_CLASSES = (
    "SSSSSSSSSS" "SSSSSFPSSS" "SSSDXCCECG"
)  # letter of each arena, ARENAS order
PAGE = 4096


def aoff(i: int) -> int:
    """Byte offset of arena ``i``: the sizes before it, each rounded up to 4 KiB."""
    return sum((size + PAGE - 1) // PAGE * PAGE for size in ARENA_SIZES[:i])


ARENA_OFFSETS = tuple(aoff(i) for i in range(NOFF))
ARENA_BYTES = aoff(NOFF)  # total arena bytes
IN_BLK = 8320  # IN / INP / SINK block layout
STOP_LINE_BYTES = 128  # STOP: one line per XCD
EPOCH_WORD_OFF = 0  # EPOCH: the u32 epoch at byte 0, the rest 0
# AG1 sub-partitions: name -> (arena, offset in it, bytes, class)
RTP2_SLOT_BYTES = 512
GOI2_COPY_BYTES = 1024
AG1_RTP2_OFF = 0
AG1_GOI2_OFF = 2 * NCTA * RTP2_SLOT_BYTES
GOI2_W_ID, GOI2_W_WT, GOI2_W_INST, GOI2_W_TOK, GOI2_WORDS = 0, 64, 128, 192, 256
SUBPARTS = {
    "RTP2": ("AG1", AG1_RTP2_OFF, 2 * NCTA * RTP2_SLOT_BYTES, "S"),
    "GOI2": ("AG1", AG1_GOI2_OFF, 2 * 8 * GOI2_COPY_BYTES, "S"),
}


def rtp2_offset(par: int, cta: int) -> int:
    """Arena byte offset of RTP2 slot (layer parity ``par``, CTA ``cta``)."""
    return aoff(OFF["AG1"]) + AG1_RTP2_OFF + (par * NCTA + cta) * RTP2_SLOT_BYTES


def goi2_offset(par: int, copy: int) -> int:
    """Arena byte offset of GOI2 copy ``copy`` (XCD) of layer parity ``par``."""
    return aoff(OFF["AG1"]) + AG1_GOI2_OFF + (par * 8 + copy) * GOI2_COPY_BYTES


# ---------------------------------------------------------------- epoch and tags
EPOCH_SKIP_LOW16 = 0xFFFF
U32 = 0xFFFFFFFF


def epoch_next(e: int) -> int:
    """step_begin's epoch step (muse_epoch_next): + 1, and + 1 again when the low 16 bits would be 0xFFFF."""
    return (e + 2) & U32 if ((e + 1) & 0xFFFF) == EPOCH_SKIP_LOW16 else (e + 1) & U32


def tag24(e: int, layer: int) -> int:
    """PAIR8 tag of (epoch, layer) (muse_tag24)."""
    return ((e & 0xFFFF) << 8) | ((layer + 1) & 0xFF)


def mono(e: int, layer: int) -> int:
    """C-class slot value of (epoch, layer) (muse_mono)."""
    return ((e << 6) | ((layer + 1) & 63)) & U32


def mge(slot: int, want: int) -> bool:
    """A C slot has reached ``want`` (not the sentinel; compared modulo 2^32)."""
    d = (slot - want) & U32
    return slot != U32 and d < 0x80000000


# ---------------------------------------------------------------- deadlines
DL_TICKS = 1_000_000_000  # 10 s of s_memrealtime
DL_MARGIN = 100_000_000  # 1 s
RT_HZ = 100_000_000  # MUSE_RT_HZ: s_memrealtime ticks a second

# ---------------------------------------------------------------- error block
# u32 [NCTA][ERR_REC_PER_CTA][ERR_REC_WORDS] in pinned host memory (MuseArgs.err)
ERR_REC_WORDS = 16
ERR_REC_PER_CTA = 12
ERR_STATUS_WORD = 11
ERR_BYTES = NCTA * ERR_REC_PER_CTA * ERR_REC_WORDS * 4
ERR_FIELDS = (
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
STATUS = {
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
ST = {name: code for code, name in STATUS.items()}
# ST_BAD: ``last`` is a bit mask of the failed entry checks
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


def err_record_offset(cta: int, wave: int) -> int:
    """Byte offset of the record of (``cta``, ``wave``) in the error block."""
    return (cta * ERR_REC_PER_CTA + wave) * ERR_REC_WORDS * 4


def err_record(words) -> dict:
    """One record's 16 u32 words -> {field: value} (``now`` = the 64-bit clock)."""
    rec = dict(zip(ERR_FIELDS, (int(w) for w in words[:12])))
    rec["now"] = rec["now_lo"] | rec["now_hi"] << 32
    return rec


class MuseLayerParams(ctypes.Structure):
    """One layer's entry of the ``[NLAYER]`` table ``MuseArgs.lp`` points at."""

    _fields_ = [
        ("abi", ctypes.c_uint32),
        ("layer", ctypes.c_uint32),
        ("type", ctypes.c_uint32),  # LT_SWA / LT_FULL
        ("flags", ctypes.c_uint32),
        ("rsv0", ctypes.c_uint64 * 2),
        ("seg", (ctypes.c_uint64 * MLP_SLOTS) * MLP_NBLK),
        ("rsv1", ctypes.c_uint64 * 4),
    ]


class MuseFwd(ctypes.Structure):
    """Device addresses of ATOM's per-step forward-vars buffers (``MuseArgs.fwd``)."""

    _fields_ = [
        ("positions", ctypes.c_void_p),
        ("slot_mapping", ctypes.c_void_p),
        ("slot_mapping_swa", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("block_table_swa", ctypes.c_void_p),
        ("context_lens", ctypes.c_void_p),
        ("kv_pool", ctypes.c_void_p),
        ("kv_pool_swa", ctypes.c_void_p),
        ("rsv", ctypes.c_uint64 * 8),
    ]


class MuseRouteStub(ctypes.Structure):
    """The stub expert path's routing tables (``MuseArgs.x``)."""

    _fields_ = [
        ("W", ctypes.c_void_p),
        ("st_wbase", ctypes.c_void_p),
        ("st_m", ctypes.c_void_p),
        ("st_e0", ctypes.c_void_p),
        ("ei_n", ctypes.c_void_p),
        ("S", ctypes.c_int32),
        ("P", ctypes.c_int32),
        ("G", ctypes.c_int32),
        ("rot", ctypes.c_int32),
    ]


class MuseArgs(ctypes.Structure):
    """The kernarg: frozen when a launch is captured into a graph."""

    _fields_ = [
        ("abi", ctypes.c_uint32),
        ("rank", ctypes.c_int32),
        ("nrank", ctypes.c_int32),
        ("l0", ctypes.c_int32),
        ("nl", ctypes.c_int32),
        ("pad0", ctypes.c_uint32),
        ("ltype", ctypes.c_uint64),  # bit l: full-attention layer
        ("w3on", ctypes.c_uint64),  # bit l + 1: layer l opens the prefetch window
        ("epoch", ctypes.c_void_p),  # const u32*: the device epoch word
        ("err", ctypes.c_void_p),  # u32*: the error block (pinned host, mapped)
        ("arena_local", ctypes.c_void_p),
        ("arena_peer", ctypes.c_void_p * 8),
        ("stream", ctypes.c_void_p),  # fp32 [8][8192]
        ("taps", ctypes.c_void_p),  # bf16 [5][8][8192]
        ("lp", ctypes.c_void_p),  # const MuseLayerParams* [NLAYER]
        ("fwd", ctypes.c_void_p),  # const MuseFwd*
        ("pf_src", ctypes.c_void_p),
        ("pf_layer_stride", ctypes.c_uint64),
        # stub section: each member retires with the stub that reads it
        ("x", MuseRouteStub),
        ("pair0", ctypes.c_void_p),
        ("a_ticks", ctypes.c_uint32 * 2),
        ("stub_ticks", ctypes.c_uint32 * 9),
        ("kv_bytes", ctypes.c_uint32 * 2),
        ("kv_src", ctypes.c_void_p),
        ("osum", ctypes.c_void_p),
    ]


# names exported by the ABI header, header name -> mirror
MIRRORS = {
    "MuseArgs": MuseArgs,
    "MuseRouteStub": MuseRouteStub,
    "MuseLayerParams": MuseLayerParams,
    "MuseFwd": MuseFwd,
}
CONSTANTS = {
    "MUSE_ABI_VERSION": ABI_VERSION,
    "MUSE_CONTRACT_VERSION": CONTRACT_VERSION,
    "MUSE_NCTA": NCTA,
    "MUSE_NTHR": NTHR,
    "MUSE_NLAYER": NLAYER,
    "MUSE_NTOK": NTOK,
    "MUSE_HIDDEN": HIDDEN,
    "MUSE_NRANK": NRANK,
    "MUSE_LT_SWA": LT_SWA,
    "MUSE_LT_FULL": LT_FULL,
    "MUSE_NL_MAX_SWA3": NL_MAX_SWA3,
    "MUSE_NL_MAX_FULL": NL_MAX_FULL,
    "MUSE_NTAP": len(TAP_LAYERS),
    "MLP_S1": MLP_S1,
    "MLP_S2": MLP_S2,
    "MLP_S3": MLP_S3,
    "MLP_S4R": MLP_S4R,
    "MLP_S4P": MLP_S4P,
    "MLP_S5U": MLP_S5U,
    "MLP_S5D": MLP_S5D,
    "MLP_S6": MLP_S6,
    "MLP_PF": MLP_PF,
    "MLP_NBLK": MLP_NBLK,
    # arena (v1.1 mirrors)
    **{f"OFF_{name}": i for i, name in enumerate(ARENAS)},
    "NOFF": NOFF,
    "LC_S": LC_S,
    "LC_P": LC_P,
    "LC_F": LC_F,
    "LC_C": LC_C,
    "LC_G": LC_G,
    "LC_X": LC_X,
    "LC_E": LC_E,
    "LC_D": LC_D,
    "ATOTAL_": ARENA_BYTES,
    "IN_BLK": IN_BLK,
    "STOP_LINE_BYTES": STOP_LINE_BYTES,
    "EPOCH_WORD_OFF": EPOCH_WORD_OFF,
    "RTP2_SLOT_BYTES": RTP2_SLOT_BYTES,
    "GOI2_COPY_BYTES": GOI2_COPY_BYTES,
    "AG1_RTP2_OFF": AG1_RTP2_OFF,
    "AG1_GOI2_OFF": AG1_GOI2_OFF,
    "GOI2_W_ID": GOI2_W_ID,
    "GOI2_W_WT": GOI2_W_WT,
    "GOI2_W_INST": GOI2_W_INST,
    "GOI2_W_TOK": GOI2_W_TOK,
    "GOI2_WORDS": GOI2_WORDS,
    # epoch, deadlines, error block
    "EPOCH_SKIP_LOW16": EPOCH_SKIP_LOW16,
    "DL_TICKS": DL_TICKS,
    "DL_MARGIN": DL_MARGIN,
    "MUSE_DL_TICKS": DL_TICKS,
    "MUSE_DL_MARGIN": DL_MARGIN,
    "MUSE_RT_HZ": RT_HZ,
    "ERR_REC_WORDS": ERR_REC_WORDS,
    "ERR_REC_PER_CTA": ERR_REC_PER_CTA,
    "ERR_STATUS_WORD": ERR_STATUS_WORD,
    "ERR_BYTES": ERR_BYTES,
    **{f"ERR_W_{name.upper()}": i for i, name in enumerate(ERR_FIELDS)},
    **{f"ST_{name}": code for code, name in STATUS.items()},
}
# header expressions evaluated element by element and at edge cases

_EPOCHS = (0, 1, 0xFFFD, 0xFFFE, 0x1FFFE, 0x12345678, 0xFFFFFFFE)
EXPRESSIONS = {
    **{f"ARENA_SZ[{i}]": size for i, size in enumerate(ARENA_SIZES)},
    **{
        f"ARENA_CLASS[{i}]": CLASS_LETTERS.index(c) for i, c in enumerate(ARENA_CLASSES)
    },
    **{f"aoff({i})": aoff(i) for i in range(NOFF + 1)},
    **{f"muse_epoch_next({e:#x}u)": epoch_next(e) for e in _EPOCHS},
    **{
        f"muse_tag24({e:#x}u,{layer}u)": tag24(e, layer)
        for e in _EPOCHS
        for layer in (0, 5, 61)
    },
    **{
        f"muse_mono({e:#x}u,{layer}u)": mono(e, layer)
        for e in _EPOCHS
        for layer in (0, 5, 61)
    },
}
STRINGS = {"MUSE_KERNEL_SWA3": KERNEL_SWA3, "MUSE_KERNEL_FULL": KERNEL_FULL}
LISTS = {"MUSE_TAP_LAYERS": TAP_LAYERS}
# header member-list macros, macro -> struct
XMACROS = {
    "MUSE_ARGS_FIELDS": "MuseArgs",
    "MUSE_ROUTE_FIELDS": "MuseRouteStub",
    "MUSE_LP_FIELDS": "MuseLayerParams",
    "MUSE_FWD_FIELDS": "MuseFwd",
}


class Member(NamedTuple):
    """One member of a flattened layout: its designator (``x.W``,
    ``sub[0].a``), offset and size in bytes, kind (``i`` signed, ``u``
    unsigned, ``f`` floating, ``p`` pointer, ``r`` struct, ``n`` union) and
    element count (1, or the product of its array extents)."""

    path: str
    offset: int
    size: int
    kind: str
    count: int


_SIGNED = frozenset("bhilq")
_UNSIGNED = frozenset("BHILQ?")
_FLOAT = frozenset("fdg")


def _element(ctype):
    """``ctype`` less its array extents, and how many extents it had."""
    dims = 0
    while isinstance(ctype, type) and issubclass(ctype, ctypes.Array):
        ctype, dims = ctype._type_, dims + 1
    return ctype, dims


def kind(ctype) -> str:
    """The kind of ``ctype``'s elements (``Member.kind``)."""
    e, _ = _element(ctype)
    if issubclass(e, ctypes.Structure):
        return "r"
    if issubclass(e, ctypes.Union):
        return "n"
    if issubclass(e, ctypes._Pointer) or e in (
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_wchar_p,
    ):
        return "p"
    try:
        code = e._type_
    except AttributeError:
        code = None
    if isinstance(code, str) and len(code) == 1:
        if code in _SIGNED:
            return "i"
        if code in _UNSIGNED:
            return "u"
        if code in _FLOAT:
            return "f"
    raise TypeError(f"no ABI kind for {e!r}")


def layout(cls, prefix: str = "", base: int = 0) -> list[Member]:
    """``cls``'s members, flattened in declaration order: each member, then --
    for a struct, or an array of structs through its element [0] -- that
    struct's members under ``member.`` / ``member[0].``."""
    out = []
    for name, ctype, *bits in cls._fields_:
        if bits:
            raise TypeError(f"{cls.__name__}.{name}: bit-fields have no offsetof")
        field = getattr(cls, name)
        e, dims = _element(ctype)
        path = prefix + name
        out.append(
            Member(
                path,
                base + field.offset,
                field.size,
                kind(ctype),
                field.size // ctypes.sizeof(e),
            )
        )
        if issubclass(e, ctypes.Structure):
            out += layout(e, path + "[0]" * dims + ".", base + field.offset)
    return out
