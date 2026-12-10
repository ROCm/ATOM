# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stage and span names that AtomRL code records, and the trainer's timing keys."""

from __future__ import annotations

STAGE_GEN = "rl.stage.gen"
STAGE_WAIT_ROLLOUT = "rl.stage.wait_rollout"  # the learner's starvation in async modes
STAGE_OLD_LOG_PROB = "rl.stage.old_log_prob"
STAGE_REF = "rl.stage.ref"
STAGE_REWARD = "rl.stage.reward"
STAGE_ADV = "rl.stage.adv"
STAGE_UPDATE_ACTOR = "rl.stage.update_actor"
STAGE_UPDATE_WEIGHTS = "rl.stage.update_weights"
STAGE_VALIDATION = "rl.stage.validation"
SPAN_SYNC_DRAIN = "rl.sync.drain"  # waiting for groups in flight at a sync
SPAN_SYNC_PAUSE = "rl.sync.pause"  # partial rollout frozen for a weight load

# The trainer's timing_raw keys, as stage names.
TIMING_TO_STAGE = {
    "gen": STAGE_GEN,
    "old_log_prob": STAGE_OLD_LOG_PROB,
    "ref": STAGE_REF,
    "reward": STAGE_REWARD,
    "adv": STAGE_ADV,
    "update_actor": STAGE_UPDATE_ACTOR,
    "update_weights": STAGE_UPDATE_WEIGHTS,
    "testing": STAGE_VALIDATION,
}
