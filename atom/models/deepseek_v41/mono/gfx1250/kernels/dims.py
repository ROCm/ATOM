# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The step kernel's model and deployment dimensions, defined once (every kernel module takes its sizes from here).

DeepSeek-V4.1-Flash, TP over ``TP`` ranks (the one place it is set, from the serving config's tensor_parallel_size: 4 or 8), DSpark with 5 draft tokens, at most 8 requests a step. Per-rank widths are the model's over
TP; the step's row counts are capacities (a build's actual rows, 6 a request, are its TR).
"""

# --- model --------------------------------------------------------------------------------------------------------
HID = 5120  # hidden size
Q_RANK = 1280  # q latent (q_lora_rank)
KV_DIM = 512  # compressed kv / head dim
Q_HEADS = 64  # attention heads
MOE_INTER = 2304  # routed / shared expert intermediate size
EXPERTS = 384  # routed experts
TOPK = 6  # experts a token
VOCAB = 129280
LAYERS = 40  # target layers
HC = 4  # mHC residual streams
INDEX_HEADS, INDEX_DIM = 32, 128
RMS_EPS = 1e-20  # rms_norm_eps

# --- the DSpark draft -----------------------------------------------------------------------------------------------
DRAFT_LAYERS = 3
DRAFT_EXPERTS, DRAFT_TOPK = 128, 3
DSPARK_W = 5  # draft tokens a request (a draft block's rows)

# --- deployment -----------------------------------------------------------------------------------------------------


def _deployment_tp() -> int:
    """The TP this process serves: the serving config's ``tensor_parallel_size`` (``set_current_atom_config`` runs in every
    ModelRunner before the mono step modules, which import this one lazily from ``install_mono_decode``, are loaded).
    No serving config set (offline compile / table tools, tests): 4, the deployment the step was first written for."""
    from atom.config import peek_current_atom_config

    cfg = peek_current_atom_config()
    return 4 if cfg is None else int(cfg.tensor_parallel_size)


TP = _deployment_tp()  # ranks (the step kernel's receive buffers, exchange sources, and every per-rank width below)
O_GROUPS, O_RANK = 8, 1024  # wo_a groups of the model, each O_RANK output rows
HEADS = Q_HEADS // TP  # attention heads a rank (TP4: 16)
GROUPS = O_GROUPS // TP  # wo_a groups a rank (TP4: 2)
MOE_I = MOE_INTER // TP  # expert intermediate columns a rank (TP4: 576)
MOE_PAD_ALIGN = 128  # the production MoE pads a rank's share to a multiple of this (FusedMoE pad_align)
MOE_IPAD = -(-MOE_I // MOE_PAD_ALIGN) * MOE_PAD_ALIGN  # MOE_I as the production MoE stores it, padded (the kernel reads its experts in place; TP4: 640, TP8: 384)
VR = VOCAB // TP  # vocab rows a rank (TP4: 32320)
MAX_REQ = 8  # requests a step
ROWS_PER_REQ = DSPARK_W + 1  # target rows a request: the anchor + its drafts
T_MAX = MAX_REQ * ROWS_PER_REQ  # 48 target rows (buffer / layout capacity)

# --- the exchange ---------------------------------------------------------------------------------------------------
TP_REGIONS = 4  # TP exchange regions of a receive half (each TP words slot: one per source rank)
TP_TG = 40960  # 16-byte words a (region, source) slot
RECV_SLOTS = TP_REGIONS * TP  # (region, source) slots of a receive half's TP area (TP4: 16)
RECV_TAIL = (2 << 20) * max(1, TP // 4)  # bytes of a receive half past the TP area: the sampling / Markov / look words (the sampling slots grow with TP)

# --- the launch -----------------------------------------------------------------------------------------------------
CTAS, THREADS, WAVES = 256, 256, 8
CL = 16  # CTAs a hardware cluster

assert Q_HEADS % TP == 0 and O_GROUPS % TP == 0 and MOE_INTER % TP == 0 and VOCAB % TP == 0
