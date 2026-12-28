# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ctypes mirrors and constants of the Muse mono v2 LM-head kernel ABI
(``k_muse_lm_head`` and its fused entries).

Pure ctypes: importing this module imports nothing else.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

CSRC = Path(__file__).resolve().parent / "csrc"
KERNEL_SOURCE = "muse_lm_head.hip"
KERNEL_NAME = "muse_lm_head"
KERNEL_ENTRY = "k_muse_lm_head"
KERNEL_ENTRY_TOPK16 = "k_muse_lm_head_topk16"
KERNEL_ENTRY_PUB = "k_muse_pub_verify_host"
KERNEL_ENTRY_VERIFY_PUB = "k_muse_verify_and_pub_host"
KERNEL_ENTRY_LM_VERIFY_PUB = "k_muse_lm_head_and_verify_pub"
NCTA = 512
NTHR = 512
PUB_NTHR = 64
SC_PUB_SEQ = (
    620416  # mirror of SC_PUB_SEQ in the lm-head kernel (device verify pub seq)
)
ARENA_BYTES = 32768
EPOCH_OFF = 4096
TOPK16_ARENA_OFF = 8192
TOPK16_ARENA_DATA_BYTES = 16384
# scratch layout: per-token top-k candidates, verify best / arrival, projection
# partials and output, arrival flags, walk ids and the sequence words.
SCRATCH_BYTES = 1048576
# ---- fused tail ABI constants ----
WALK_T = 7
WALK_K = 16
WALK_R = 256
SC_PROJ_OUT = 528384


class LmHeadArgs(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_uint32),
        ("nrank", ctypes.c_uint32),
        ("vocab_shard", ctypes.c_uint32),
        ("ntiles", ctypes.c_uint32),
        ("weight", ctypes.c_uint64),
        ("hidden", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("arena_local", ctypes.c_uint64),
        ("arena_peer", ctypes.c_uint64 * 8),
        ("out_vals", ctypes.c_uint64),
        # appended optional fused-walk ABI (all zero => disabled / old behavior)
        ("proj_weight", ctypes.c_uint64),
        ("pred_cb", ctypes.c_uint64),
        ("succ_cb", ctypes.c_uint64),
        ("anchor_ids", ctypes.c_uint64),
        ("draft_ids", ctypes.c_uint64),
        ("mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("vocab_size", ctypes.c_uint32),
        (
            "pad0",
            ctypes.c_uint32,
        ),  # @180: anchor_i32 flag (1 = int32 anchor_ids, 0 = int64)
        ("pad1", ctypes.c_uint64),  # @184: host_draft_ring devptr (0 => off)
    ]


assert (
    ctypes.sizeof(LmHeadArgs) == 192 and LmHeadArgs.pad0.offset == 180
)  # kernel static_assert
assert LmHeadArgs.pad1.offset == 184


class PubVerifyArgs(ctypes.Structure):
    """Mapped-host verify publisher args (mirror of the kernel's PubVerifyArgs)."""

    _fields_ = [
        ("verify_ring", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("seq", ctypes.c_uint64),
        ("draft_seq", ctypes.c_uint64),
        ("spec_stride", ctypes.c_uint32),
        ("draft_arm", ctypes.c_uint32),
    ]


assert ctypes.sizeof(PubVerifyArgs) == 48  # kernel static_assert
assert PubVerifyArgs.spec_stride.offset == 40 and PubVerifyArgs.draft_arm.offset == 44


class VerifyAndPubArgs(ctypes.Structure):
    """Fused verify and mapped-host publish args (mirror of the kernel's VerifyAndPubArgs).

    requests == 1, num_tokens_per_req == 8 (ROWS): target_idx [0..6], bonus_idx [7], cu [7] and SP == 8 are fixed compile-time constants. cond_rates == 0 selects exact match, else synthetic sampling. The publish seq is device-side SC_PUB_SEQ (no dynamic seq kernarg).
    """

    _fields_ = [
        ("verify_ring", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("head_ids", ctypes.c_uint64),
        ("input_ids", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("next_ids", ctypes.c_uint64),
        ("launches", ctypes.c_uint64),
        ("cond_rates", ctypes.c_uint64),
        ("seed_base", ctypes.c_uint64),
        ("draft_arm", ctypes.c_uint64),
        ("pad0", ctypes.c_uint64),
    ]


assert ctypes.sizeof(VerifyAndPubArgs) == 96  # kernel static_assert
assert VerifyAndPubArgs.cond_rates.offset == 64
assert VerifyAndPubArgs.seed_base.offset == 72
assert VerifyAndPubArgs.draft_arm.offset == 80


class LmHeadMetaArgs(ctypes.Structure):
    """Fused block-metadata tail args (112 B, mirror of the kernel's LmHeadMetaArgs).

    ``flags & 1`` enables the unified-step row-0 write of anchor_positions, anchor_ids, block_positions, slots, ctx_lens and (``flags & 2``) ctx_n = 8 at the tail of the lm-head launch. All-zero flags keeps the original behavior.
    """

    _fields_ = [
        ("anchor_ptr", ctypes.c_uint64),
        ("bt_ptr", ctypes.c_uint64),
        ("alloc_ptr", ctypes.c_uint64),
        ("ids_out_ptr", ctypes.c_uint64),
        ("pos_out_ptr", ctypes.c_uint64),
        ("slot_out_ptr", ctypes.c_uint64),
        ("ctx_out_ptr", ctypes.c_uint64),
        ("ctx_n_ptr", ctypes.c_uint64),
        ("positions_ptr", ctypes.c_uint64),
        ("bt_stride", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("entry_tokens", ctypes.c_uint32),
        ("vocab_max", ctypes.c_uint32),
        ("pad_ctx_len", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("scheduled_bs", ctypes.c_uint32),
        ("rsv", ctypes.c_uint32 * 3),
    ]


assert ctypes.sizeof(LmHeadMetaArgs) == 112  # kernel static_assert
for _name, _off in (
    ("anchor_ptr", 0),
    ("bt_ptr", 8),
    ("alloc_ptr", 16),
    ("ids_out_ptr", 24),
    ("pos_out_ptr", 32),
    ("slot_out_ptr", 40),
    ("ctx_out_ptr", 48),
    ("ctx_n_ptr", 56),
    ("positions_ptr", 64),
    ("bt_stride", 72),
    ("cols", 76),
    ("entry_tokens", 80),
    ("vocab_max", 84),
    ("pad_ctx_len", 88),
    ("flags", 92),
    ("scheduled_bs", 96),
    ("rsv", 100),
):
    assert getattr(LmHeadMetaArgs, _name).offset == _off, _name

META_FLAG_ENABLE = 1
META_FLAG_WRITE_CTX_N = 2


class LmHeadVerifyPubArgs(ctypes.Structure):
    """Fused lm-head + verify-publish args (400 B = LmHeadArgs 192 B + VerifyAndPubArgs 96 B + LmHeadMetaArgs 112 B).

    Same field order and byte offsets as the concatenation of the existing mirrors; duplicate field names on the two halves are suffixed ``v_`` on the VerifyAndPubArgs part. Never reuses LmHeadArgs.pad1 for this ABI.
    """

    _fields_ = [
        # LmHeadArgs (bytes 0..191)
        ("rank", ctypes.c_uint32),
        ("nrank", ctypes.c_uint32),
        ("vocab_shard", ctypes.c_uint32),
        ("ntiles", ctypes.c_uint32),
        ("weight", ctypes.c_uint64),
        ("hidden", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("arena_local", ctypes.c_uint64),
        ("arena_peer", ctypes.c_uint64 * 8),
        ("out_vals", ctypes.c_uint64),
        ("proj_weight", ctypes.c_uint64),
        ("pred_cb", ctypes.c_uint64),
        ("succ_cb", ctypes.c_uint64),
        ("anchor_ids", ctypes.c_uint64),
        ("draft_ids", ctypes.c_uint64),
        ("mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("vocab_size", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("pad1", ctypes.c_uint64),
        # VerifyAndPubArgs (bytes 192..287)
        ("verify_ring", ctypes.c_uint64),
        ("v_scratch", ctypes.c_uint64),
        ("head_ids", ctypes.c_uint64),
        ("input_ids", ctypes.c_uint64),
        ("v_out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("next_ids", ctypes.c_uint64),
        ("launches", ctypes.c_uint64),
        ("cond_rates", ctypes.c_uint64),
        ("seed_base", ctypes.c_uint64),
        ("draft_arm", ctypes.c_uint64),
        ("v_pad0", ctypes.c_uint64),
        # LmHeadMetaArgs (bytes 288..399; the first 288 bytes stay frozen)
        ("meta", LmHeadMetaArgs),
    ]


assert ctypes.sizeof(LmHeadVerifyPubArgs) == 400
assert ctypes.sizeof(LmHeadArgs) == 192 and ctypes.sizeof(VerifyAndPubArgs) == 96
assert ctypes.sizeof(LmHeadMetaArgs) == 112
assert LmHeadVerifyPubArgs.meta.offset == 288
for _name, _ in LmHeadArgs._fields_:
    assert (
        getattr(LmHeadVerifyPubArgs, _name).offset == getattr(LmHeadArgs, _name).offset
    ), _name
for _name, _ in VerifyAndPubArgs._fields_:
    _fused_name = {
        "scratch": "v_scratch",
        "out_ids": "v_out_ids",
        "pad0": "v_pad0",
    }.get(_name, _name)
    assert (
        getattr(LmHeadVerifyPubArgs, _fused_name).offset
        == 192 + getattr(VerifyAndPubArgs, _name).offset
    ), _name
assert LmHeadVerifyPubArgs.draft_arm.offset == 272
assert LmHeadVerifyPubArgs.v_pad0.offset == 280
assert LmHeadVerifyPubArgs.pad1.offset == 184
