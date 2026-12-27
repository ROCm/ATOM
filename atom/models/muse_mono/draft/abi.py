# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ctypes mirrors of the draft kernel ABI (MD_ABI_VERSION 2): the by-value
argument of ``k_muse_draft`` (``MdArgs``) and its per-layer table
(``MdLayer``, ``[NLAYER]`` in device memory), with the header's geometry, GEMV
deals, tags, arena / scratch offsets and error-record layout.

Pointers are ``c_void_p``: the host stores device addresses (ints) in them.
Pure ctypes: importing this module imports nothing else.
"""

from __future__ import annotations

import ctypes
from typing import NamedTuple

ABI_VERSION = 2  # MD_ABI_VERSION
KERNEL = "k_muse_draft"  # MD_KERNEL

# geometry (MD_*)
NCTA, NTHR, NWAVE, NRANK = 256, 512, 8, 8
T, NCTX = 8, 8
HID, OWN, NTAP, FCK = 8192, 1024, 5, 40960
NQ, HD, QROWS, QKV = 8, 128, 1024, 1280
INTER, GU = 3584, 7168
COEF, COEF_R, GROUP, NGROUP = 2048, 256, 16, 512
NLAYER = 5
SUB, NSUB = 128, 64
NSEG, SEGK, MAXWIN = 64, 32, 2048


class Gemv(NamedTuple):
    """One GEMV's deal (``MdGemv``): rows / 16, K / 32, K parts, B columns."""

    tiles: int
    kc: int
    parts: int
    tokens: int


G_FC = Gemv(64, 1280, 16, 8)
G_KP = Gemv(16, 256, 16, 8)
G_QKV = Gemv(80, 256, 8, 16)
G_O = Gemv(512, 32, 2, 8)
G_GU = Gemv(448, 256, 4, 8)
G_DN = Gemv(512, 112, 2, 8)
GEMVS = {
    "MD_G_FC": G_FC,
    "MD_G_KP": G_KP,
    "MD_G_QKV": G_QKV,
    "MD_G_O": G_O,
    "MD_G_GU": G_GU,
    "MD_G_DN": G_DN,
}
CHUNK_BYTES, PART_UNIT_BYTES = 1024, 2048

# tags: ((epoch & 0xFFFFFF) << 8) | id
RID_R0, GID_FC = 1, 64


def rid(layer: int, k: int) -> int:
    """MD_RID: layer ``layer``'s round ``k`` (1 .. 6)."""
    return 2 + 6 * layer + k - 1


def gid(layer: int, g: int) -> int:
    """MD_GID: layer ``layer``'s GEMV ``g`` (0 kp_attn, 1 qkv, 2 o, 3 kp_mlp,
    4 gate_up, 5 down)."""
    return 65 + 6 * layer + g


def tag(epoch: int, ident: int) -> int:
    """The tag a launch of epoch ``epoch`` writes with id ``ident``."""
    return ((epoch & 0xFFFFFF) << 8) | ident


# the peer arena (MD_AR_*), per source rank (MD_*_SRC)
AGS_SRC, AGC_SRC, RS_SRC = 4160 * 8, 1024 * 8, 4096 * 8
AR_R0 = 0
AR_R1 = 266240
AR_R2 = AR_R1 + 65536
AR_R3 = AR_R2 + 262144
AR_R4 = AR_R3 + 266240
AR_R5 = AR_R4 + 65536
AR_R6 = AR_R5 + 262144
AR_EMB = AR_R6 + 266240  # 1,454,080 (MD_ABI_VERSION 2: 2 x 16 KiB embedding rows)
EMB_SLOT_BYTES = 16384
AR_EMB_FLG = (
    AR_EMB + 2 * EMB_SLOT_BYTES
)  # 1,486,848: 64 B reserved (data uses zs_enc4 self-tag)
ARENA_BYTES = AR_EMB_FLG + 64  # 1,486,912

# local scratch (MD_SC_*)
SC_BAR = 0
SC_PART = 20480
SC_FC = SC_PART + 1792 * 2048
SC_RA = SC_FC + 131072
SC_RB = SC_RA + 131072
SC_ST_CTX = SC_RB + 131072
SC_ST_IN = SC_ST_CTX + 2048
SC_ST_POST = SC_ST_IN + 2048
SC_COEF_A = SC_ST_POST + 2048
SC_COEF_M = SC_COEF_A + 32768
SC_Q8 = SC_COEF_M + 32768
SC_O = SC_Q8 + 16384
SC_MID = SC_O + 16384
SC_AML = SC_MID + 57344
SC_AACC = SC_AML + 32768
SCRATCH_BYTES = SC_AACC + 2097152  # 6,375,424

# the error block: u32 [NCTA][NWAVE][16] (MD_ERR_*), status codes (MD_ST_*)
ERR_REC_WORDS, ERR_STATUS_WORD = 16, 11
ERR_BYTES = NCTA * NWAVE * ERR_REC_WORDS * 4
ST_DL_PART, ST_DL_ROUND, ST_DL_BAR, ST_BAD, ST_DL_EMB = 40, 41, 42, 43, 44
STATUS_TEXT = {
    ST_DL_PART: "a GEMV partial past its deadline",
    ST_DL_ROUND: "a peer round past its deadline",
    ST_DL_BAR: "the grid barrier past its deadline",
    ST_BAD: "an ABI mismatch",
    ST_DL_EMB: "an embedding flag past its deadline",
}
ERR_FIELDS = (
    "rank",
    "cta",
    "wave",
    "lane",
    "layer",
    "id",
    "phase",
    "last",
    "expected",
    "now_lo",
    "now_hi",
    "status",
)
PHASES = {
    1: "entry",
    2: "fc",
    3: "R0",
    4: "kernel_projection",
    5: "R1/R4",
    6: "qkv",
    7: "attention",
    8: "o_proj",
    9: "owners",
    10: "R3/R6",
    11: "gate_up",
    12: "down",
    13: "barrier",
    14: "embedding",
}
DL_TICKS = 1_000_000_000  # s_memrealtime ticks (100 MHz) a wait may take


class MdLayer(ctypes.Structure):
    """One layer's entry of the ``[NLAYER]`` table ``MdArgs.layers`` points at."""

    _fields_ = [
        ("w_kpa", ctypes.c_void_p),
        ("w_qkv", ctypes.c_void_p),
        ("w_o", ctypes.c_void_p),
        ("w_kpm", ctypes.c_void_p),
        ("w_gu", ctypes.c_void_p),
        ("w_dn", ctypes.c_void_p),
        ("n_in", ctypes.c_void_p),
        ("n_post", ctypes.c_void_p),
        ("n_q", ctypes.c_void_p),
        ("n_k", ctypes.c_void_p),
        ("cb_attn", ctypes.c_void_p),
        ("cb_mlp", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("rsv", ctypes.c_uint64 * 2),
    ]


class MdArgs(ctypes.Structure):
    """The kernarg: frozen when a launch is captured into a graph."""

    _fields_ = [
        ("abi", ctypes.c_uint32),
        ("rank", ctypes.c_int32),
        ("page", ctypes.c_int32),
        ("window", ctypes.c_int32),
        ("rope_max", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("pad0", ctypes.c_uint32 * 2),
        ("epoch", ctypes.c_void_p),
        ("err", ctypes.c_void_p),
        ("arena_local", ctypes.c_void_p),
        ("arena_peer", ctypes.c_void_p * 8),
        ("scratch", ctypes.c_void_p),
        ("layers", ctypes.c_void_p),
        ("w_fc", ctypes.c_void_p),
        ("n_hidden", ctypes.c_void_p),
        ("n_final", ctypes.c_void_p),
        ("rope_cos", ctypes.c_void_p),
        ("rope_sin", ctypes.c_void_p),
        ("taps", ctypes.c_void_p),
        ("ctx_pos", ctypes.c_void_p),
        ("ctx_slot", ctypes.c_void_p),
        ("ctx_n", ctypes.c_void_p),
        ("emb", ctypes.c_void_p),
        ("blk_pos", ctypes.c_void_p),
        ("blk_slot", ctypes.c_void_p),
        ("ctx_len", ctypes.c_void_p),
        ("blk_table", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        # appended MD_ABI_VERSION 2
        ("emb_weight", ctypes.c_void_p),
        ("emb_ids", ctypes.c_void_p),
        ("vocab_start", ctypes.c_int32),
        ("vocab_end", ctypes.c_int32),
        ("noise_id", ctypes.c_int32),
        ("tap_ptr", ctypes.c_void_p * 5),
    ]


# names exported by the ABI header, header name -> mirror
MIRRORS = {"MdLayer": MdLayer, "MdArgs": MdArgs}
CONSTANTS = {
    "MD_ABI_VERSION": ABI_VERSION,
    "MD_NCTA": NCTA,
    "MD_NTHR": NTHR,
    "MD_NWAVE": NWAVE,
    "MD_NRANK": NRANK,
    "MD_T": T,
    "MD_NCTX": NCTX,
    "MD_HID": HID,
    "MD_OWN": OWN,
    "MD_NTAP": NTAP,
    "MD_FCK": FCK,
    "MD_NQ": NQ,
    "MD_HD": HD,
    "MD_QROWS": QROWS,
    "MD_QKV": QKV,
    "MD_INTER": INTER,
    "MD_GU": GU,
    "MD_COEF": COEF,
    "MD_COEF_R": COEF_R,
    "MD_GROUP": GROUP,
    "MD_NGROUP": NGROUP,
    "MD_NLAYER": NLAYER,
    "MD_SUB": SUB,
    "MD_NSUB": NSUB,
    "MD_NSEG": NSEG,
    "MD_SEGK": SEGK,
    "MD_MAXWIN": MAXWIN,
    "MD_CHUNK_BYTES": CHUNK_BYTES,
    "MD_PART_UNIT_BYTES": PART_UNIT_BYTES,
    "MD_RID_R0": RID_R0,
    "MD_GID_FC": GID_FC,
    "MD_AGS_SRC": AGS_SRC,
    "MD_AGC_SRC": AGC_SRC,
    "MD_RS_SRC": RS_SRC,
    "MD_AR_R0": AR_R0,
    "MD_AR_R1": AR_R1,
    "MD_AR_R2": AR_R2,
    "MD_AR_R3": AR_R3,
    "MD_AR_R4": AR_R4,
    "MD_AR_R5": AR_R5,
    "MD_AR_R6": AR_R6,
    "MD_AR_EMB": AR_EMB,
    "MD_AR_EMB_SLOT": EMB_SLOT_BYTES,
    "MD_AR_EMB_FLG": AR_EMB_FLG,
    "MD_ARENA_BYTES": ARENA_BYTES,
    "MD_SC_BAR": SC_BAR,
    "MD_SC_PART": SC_PART,
    "MD_SC_FC": SC_FC,
    "MD_SC_RA": SC_RA,
    "MD_SC_RB": SC_RB,
    "MD_SC_ST_CTX": SC_ST_CTX,
    "MD_SC_ST_IN": SC_ST_IN,
    "MD_SC_ST_POST": SC_ST_POST,
    "MD_SC_COEF_A": SC_COEF_A,
    "MD_SC_COEF_M": SC_COEF_M,
    "MD_SC_Q8": SC_Q8,
    "MD_SC_O": SC_O,
    "MD_SC_MID": SC_MID,
    "MD_SC_AML": SC_AML,
    "MD_SC_AACC": SC_AACC,
    "MD_SCRATCH_BYTES": SCRATCH_BYTES,
    "MD_ERR_REC_WORDS": ERR_REC_WORDS,
    "MD_ERR_STATUS_WORD": ERR_STATUS_WORD,
    "MD_ERR_BYTES": ERR_BYTES,
    "MD_ST_DL_PART": ST_DL_PART,
    "MD_ST_DL_ROUND": ST_DL_ROUND,
    "MD_ST_DL_BAR": ST_DL_BAR,
    "MD_ST_BAD": ST_BAD,
    "MD_ST_DL_EMB": ST_DL_EMB,
}
STRINGS = {"MD_KERNEL": KERNEL}


def error_records(words) -> list[dict]:
    """The records of a ``[NCTA * NWAVE * 16]`` u32 error block that carry a
    status, as dicts of ``ERR_FIELDS`` (plus ``what`` and ``phase_name``)."""
    out = []
    for i in range(0, len(words) - ERR_REC_WORDS + 1, ERR_REC_WORDS):
        rec = [int(w) & 0xFFFFFFFF for w in words[i : i + ERR_REC_WORDS]]
        status = rec[ERR_STATUS_WORD]
        if status == 0:
            continue
        d = dict(zip(ERR_FIELDS, rec))
        d["what"] = STATUS_TEXT.get(status, f"status {status}")
        d["phase_name"] = PHASES.get(d["phase"], str(d["phase"]))
        out.append(d)
    return out
