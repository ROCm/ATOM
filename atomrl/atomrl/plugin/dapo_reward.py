# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DAPO overlong reward shaping for Megatron hosts (slime, vime, miles).

Pass ``--custom-reward-post-process-path
atomrl.plugin.dapo_reward.overlong_reward_post_process``. It applies verl's
DAPO overlong-buffer penalty to every sample's score, then centers and
std-normalizes rewards within each prompt group as the hosts' GRPO default
does. The dynamic-sampling filter runs before this, on the unshaped score, so
groups are kept by accuracy as in verl's ``filter_groups.metric=acc``.

``ATOMRL_PLUGIN_OVERLONG_BUFFER_LEN`` (default 512) and
``ATOMRL_PLUGIN_OVERLONG_PENALTY`` (default 1.0) set the buffer; the expected
length is ``rollout_max_response_len`` minus the buffer.
"""

from __future__ import annotations

import os
import statistics
from typing import Any


def overlong_penalty(response_length: int, max_response_len: int) -> float:
    buffer_len = int(os.environ.get("ATOMRL_PLUGIN_OVERLONG_BUFFER_LEN", "512"))
    factor = float(os.environ.get("ATOMRL_PLUGIN_OVERLONG_PENALTY", "1.0"))
    if not 0 < buffer_len <= max_response_len:
        raise ValueError(
            f"overlong buffer {buffer_len} must be in (0, {max_response_len}]"
        )
    exceed = response_length - (max_response_len - buffer_len)
    return min(0.0, -exceed / buffer_len * factor)


def _group_keys(args: Any, samples: list[Any]) -> list[Any]:
    indices = [getattr(sample, "group_index", None) for sample in samples]
    if all(index is not None for index in indices):
        return indices
    if any(index is not None for index in indices):
        raise ValueError("group_index must be set on every sample or none of them")
    group_size = int(args.n_samples_per_prompt)
    return [position // group_size for position in range(len(samples))]


def overlong_reward_post_process(args: Any, samples: list[Any]):
    """Return ``(raw_rewards, shaped_and_normalized_rewards)``."""
    if any(isinstance(sample, list) for sample in samples):
        raise NotImplementedError("segmented agent samples are not supported")
    max_response_len = int(args.rollout_max_response_len)
    raw = [float(sample.get_reward_value(args)) for sample in samples]
    shaped = [
        reward + overlong_penalty(int(sample.response_length), max_response_len)
        for sample, reward in zip(samples, raw, strict=True)
    ]
    groups: dict[Any, list[int]] = {}
    for position, key in enumerate(_group_keys(args, samples)):
        groups.setdefault(key, []).append(position)
    normalize_std = getattr(args, "grpo_std_normalization", True)
    rewards = list(shaped)
    for positions in groups.values():
        values = [shaped[i] for i in positions]
        mean = statistics.fmean(values)
        std = statistics.stdev(values) if normalize_std and len(values) > 1 else None
        for i in positions:
            rewards[i] = shaped[i] - mean
            if std is not None:
                rewards[i] /= std + 1e-6
    return raw, rewards
