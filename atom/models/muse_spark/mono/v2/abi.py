# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Python mirror of the v2 kernel ABI header (k_muse_v2)."""

from __future__ import annotations

import ctypes

ABI_VERSION = 1
NCTA = 256
NTHR = 512
NRANK = 8
NLAYER = 62
NTOK = 8
HID = 8192
TAP_LAYERS = (1, 16, 30, 44, 59)

LF_FULL = 1 << 0
LF_BF16_MOE = 1 << 1

EPOCH_OFF = 5410816
EMB_OFF = 5414912  # MV2_AR_EMB: after the 4 KiB EPOCH region (zero overlap)
EMB_SLOT_BYTES = 16384  # one bf16 [8192] embedding row per token
EMB_TOKENS = 8
EMB_BYTES = EMB_TOKENS * EMB_SLOT_BYTES  # 8 x 16 KiB = 131,072 B zero-sentinel rows
ARENA_BYTES = EMB_OFF + EMB_BYTES  # 5,545,984 B
SCRATCH_BYTES = 6557696
KERNEL = "k_muse_v2"
assert EPOCH_OFF + 4096 == EMB_OFF, (EPOCH_OFF, EMB_OFF)
assert EMB_OFF + EMB_BYTES == ARENA_BYTES, (EMB_OFF, EMB_BYTES, ARENA_BYTES)
assert EMB_OFF % 16 == 0 and ARENA_BYTES == 5545984, (EMB_OFF, ARENA_BYTES)


class Mv2Layer(ctypes.Structure):
    _fields_ = [
        ("w_in_norm", ctypes.c_uint64),
        ("w_qkvg", ctypes.c_uint64),
        ("k_cache", ctypes.c_uint64),
        ("v_cache", ctypes.c_uint64),
        ("k_s0", ctypes.c_uint32),
        ("k_s1", ctypes.c_uint32),
        ("v_s0", ctypes.c_uint32),
        ("v_s1", ctypes.c_uint32),
        ("npage", ctypes.c_uint32),
        ("npt", ctypes.c_uint32),
        ("max_pos", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("cos_cache", ctypes.c_uint64),
        ("sin_cache", ctypes.c_uint64),
        ("w_o", ctypes.c_uint64),
        ("alpha1", ctypes.c_uint64),
        ("beta1", ctypes.c_uint64),
        ("w_pre_ffn", ctypes.c_uint64),
        ("w_router", ctypes.c_uint64),
        ("router_bias", ctypes.c_uint64),
        ("w_pre_exp", ctypes.c_uint64),
        ("w_pre_norm", ctypes.c_uint64),
        ("w13", ctypes.c_uint64),
        ("w13_scale", ctypes.c_uint64),
        ("w2", ctypes.c_uint64),
        ("w2_scale", ctypes.c_uint64),
        ("w_post_norm", ctypes.c_uint64),
        ("w_post_exp", ctypes.c_uint64),
        ("w_post_ffn", ctypes.c_uint64),
        ("alpha2", ctypes.c_uint64),
        ("beta2", ctypes.c_uint64),
        ("rsv", ctypes.c_uint64 * 5),
    ]


class Mv2Args(ctypes.Structure):
    _fields_ = [
        ("abi", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("nrank", ctypes.c_uint32),
        ("l0", ctypes.c_uint32),
        ("nl", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("layers", ctypes.c_uint64),
        ("stream", ctypes.c_uint64),
        ("taps", ctypes.c_uint64),
        ("fwd", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("arena_local", ctypes.c_uint64),
        ("arena_peer", ctypes.c_uint64 * 8),
        ("pad1", ctypes.c_uint64),
        # ---- optional embedding tail (offsets 0..143 stay frozen) ----
        ("emb_weight", ctypes.c_uint64),
        ("emb_ids", ctypes.c_uint64),
        ("vocab_start", ctypes.c_uint32),
        ("vocab_end", ctypes.c_uint32),
        ("vocab_total", ctypes.c_uint32),
    ]


assert ctypes.sizeof(Mv2Layer) == 256, ctypes.sizeof(Mv2Layer)
assert ctypes.sizeof(Mv2Args) == 176, ctypes.sizeof(Mv2Args)
assert Mv2Args.abi.offset == 0 and Mv2Args.pad0.offset == 20, "pad0 offset"
assert Mv2Args.arena_peer.offset == 72 and Mv2Args.pad1.offset == 136, "frozen offsets"
assert (
    Mv2Args.emb_weight.offset == 144 and Mv2Args.emb_ids.offset == 152
), "embedding tail"
assert (
    Mv2Args.vocab_start.offset == 160 and Mv2Args.vocab_end.offset == 164
), "embedding tail"
assert Mv2Args.vocab_total.offset == 168, "embedding tail"
