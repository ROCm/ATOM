# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Modified by Advanced Micro Devices, Inc.
# Source: https://github.com/verl-project/verl/blob/8357f1e0a7ce4c06dc970c2c637d49b33815f5cc/verl/trainer/ppo/core_algos.py

#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pluggable advantage estimator registry.

Each estimator has signature ``(batch: DataProto, config: AtomRLConfig) -> DataProto``
and populates ``batch.tensors["advantages"]`` (and optionally ``batch.tensors["returns"]``).

New estimators derived from verl/trainer/ppo/core_algos.py L334-865.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Mapping

import numpy as np
import torch
from torch import Tensor

from atomrl.algorithms.dapo_sampling import overlong_buffer_penalty
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ADV_ESTIMATOR_REGISTRY: dict[str, Callable[[DataProto, AtomRLConfig], DataProto]] = {}


def register_adv_est(name: str) -> Callable:
    """Decorator that registers an advantage estimator function by *name*."""

    def wrapper(fn: Callable[[DataProto, AtomRLConfig], DataProto]) -> Callable:
        if name in ADV_ESTIMATOR_REGISTRY:
            logger.warning("Overwriting advantage estimator '%s'.", name)
        ADV_ESTIMATOR_REGISTRY[name] = fn
        return fn

    return wrapper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _masked_whiten(
    values: Tensor, mask: Tensor, shift_mean: bool = True, *, distributed: bool = False
) -> Tensor:
    """Whiten valid returns over the original batch, even on an empty shard."""
    valid = values[mask.bool()]
    if distributed:
        # All ranks join both reductions. Center before squaring to preserve
        # the sample variance when rewards have a large common offset.
        valid = valid.double()
        stats = torch.stack((valid.sum(), valid.new_tensor(valid.numel())))
        torch.distributed.all_reduce(stats)
        if stats[1] < 2:
            return values
        mean = stats[0] / stats[1]
        squares = (valid - mean).square().sum()
        torch.distributed.all_reduce(squares)
        std = (squares / (stats[1] - 1)).sqrt()
    else:
        if valid.numel() < 2:
            return values
        mean, std = valid.mean(), valid.std()
    centered = values - mean if shift_mean else values
    return centered / std.clamp(min=1e-8) * mask.float()


def _sharded(batch: DataProto) -> bool:
    return bool(batch.meta.get("balanced_data_parallel"))


# Response-aligned tensors whose width the attention mask fallback aligns to.
_RESPONSE_TENSORS = (
    "log_probs",
    "old_log_probs",
    "ref_log_probs",
    "advantages",
    "returns",
    "values",
)


def aligned_response_mask(
    tensors: Mapping[str, Tensor], width: int | None = None
) -> Tensor | None:
    """Return ``response_mask`` if present, else the aligned ``attention_mask``.

    The attention mask is ``[B, S]``; the response tensors (log-probs,
    advantages, values, returns) are ``[B, S-1]``, and their column t is token
    t + 1. The fallback keeps the attention mask's last ``width`` columns, which
    drops column 0; a mask already ``width`` wide is returned as it is. ``width``
    defaults to that of the batch's token-level log-probs, advantages, returns
    or values; with none of them, the attention mask is returned whole. The
    dtype is left to the caller.
    """
    if "response_mask" in tensors:
        return tensors["response_mask"]
    mask = tensors.get("attention_mask")
    if mask is None:
        return None
    if width is None:
        widths = (
            tensors[k].shape[-1]
            for k in _RESPONSE_TENSORS
            if k in tensors and tensors[k].dim() > 1
        )
        width = next(widths, mask.shape[-1])
    return mask[..., -width:]


def _response_mask_from_batch(
    batch: DataProto, width: int | None = None
) -> Tensor | None:
    """Return the boolean response mask of ``aligned_response_mask``."""
    mask = aligned_response_mask(batch.tensors, width)
    return None if mask is None else mask.to(dtype=torch.bool)


def _last_token_indices(attention_mask: Tensor) -> Tensor:
    """Return index of the last valid token per row (0-based)."""
    # Prompt positions, left padding and filtered tokens can precede the
    # response. Counts alone cannot locate its terminal reward.
    columns = torch.arange(attention_mask.size(-1), device=attention_mask.device)
    return torch.where(attention_mask.bool(), columns, 0).amax(dim=-1)


def _scalar_rewards_to_token_rewards(rewards: Tensor, attention_mask: Tensor) -> Tensor:
    """Scatter final scalar rewards onto the last valid timestep."""
    b, t = attention_mask.shape
    device = attention_mask.device
    dtype = rewards.dtype
    if rewards.dim() > 1:
        rewards = rewards.squeeze(-1)
    out = torch.zeros(b, t, device=device, dtype=dtype)
    rows = torch.arange(b, device=device)
    if t == 0:
        return out
    last = _last_token_indices(attention_mask)
    out[rows, last] = rewards.masked_fill(~attention_mask.bool().any(dim=-1), 0)
    return out


def _gae_returns(
    token_rewards: Tensor,
    values: Tensor,
    attention_mask: Tensor,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """GAE-Lambda over valid response tokens, with zero terminal bootstrap."""
    valid = attention_mask.bool()
    b, seq = values.shape
    next_value = values.new_zeros(b)
    next_adv = values.new_zeros(b)
    adv = torch.zeros_like(
        token_rewards, dtype=torch.promote_types(values.dtype, token_rewards.dtype)
    )
    for t in range(seq - 1, -1, -1):
        # Prompt, padding and filtered columns neither contribute value nor
        # advance the discount. The final valid token has no successor.
        keep = valid[:, t]
        value = values[:, t]
        delta = token_rewards[:, t] + gamma * next_value - value
        next_adv = torch.where(keep, delta + gamma * lam * next_adv, next_adv)
        next_value = torch.where(keep, value, next_value)
        adv[:, t] = torch.where(keep, next_adv, 0.0)
    return adv, (adv + values).masked_fill(~valid, 0)


def _apply_overlong_shaping(
    rewards: Tensor,
    batch: DataProto,
    max_len: int,
    penalty: float,
) -> Tensor:
    """Subtract a linear penalty when sequence length exceeds *max_len*."""
    if penalty <= 0.0:
        return rewards
    lengths = batch.meta.get("response_lengths")
    if lengths is None:
        return rewards
    lens_t = torch.as_tensor(lengths, device=rewards.device, dtype=torch.float32)
    if lens_t.shape[0] != rewards.shape[0]:
        return rewards
    over = torch.clamp(lens_t - float(max_len), min=0.0)
    shaped = rewards.to(dtype=torch.float32) - penalty * over
    return shaped.to(dtype=rewards.dtype)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def _sequence_rewards(batch: DataProto) -> Tensor:
    """Group estimators need one score per response, including its KL cost."""
    rewards = batch.tensors["rewards"]
    if rewards.ndim == 2 and batch.meta.get("kl_penalty_applied"):
        # apply_kl_penalty, the only setter of the flag, requires a mask.
        mask = _response_mask_from_batch(batch)
        summed = rewards.masked_fill(~mask, 0).sum(-1)
        scores = batch.tensors.get("sequence_scores")
        if scores is None:
            return summed
        # With no accepted token there is no KL cost and no token holding the
        # score, so the response keeps its score, as it does without KL.
        return torch.where(mask.any(-1), summed, scores.to(summed.dtype))
    return rewards.squeeze(-1) if rewards.ndim > 1 else rewards


@register_adv_est("grpo")
def compute_grpo_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """Group-based mean/std normalization (GRPO)."""
    if "rewards" not in batch.tensors:
        raise KeyError("GRPO requires tensor key 'rewards' on the batch.")
    rewards = _sequence_rewards(batch)
    cfg = config.algorithm.grpo
    g = cfg.num_generations
    if rewards.shape[0] % g != 0:
        raise ValueError(
            f"Batch size {rewards.shape[0]} not divisible by num_generations={g}."
        )
    grouped = rewards.view(-1, g)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-8)
    adv = (grouped - mean) / std
    adv_flat = adv.reshape(-1)
    batch.tensors["advantages"] = adv_flat
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "GRPO advantages: mean=%.6f std=%.6f",
            adv_flat.mean().item(),
            adv_flat.std().item(),
        )
    return batch


@register_adv_est("grpo_leave_one_out")
def compute_grpo_leave_one_out_advantage(
    batch: DataProto, config: AtomRLConfig
) -> DataProto:
    """NeMo-RL's GRPO advantage (``use_leave_one_out_baseline`` and
    ``normalize_rewards``).

    Each sample is measured against the other ``g - 1`` of its group: its
    baseline is their mean and its scale their sample std. The difference is
    divided by ``std + 1e-6`` only where those others vary; when they all share
    one reward (e.g. the single correct answer of a group) it stays unscaled. A
    group of one has no baseline and gets zero advantage.
    """
    if "rewards" not in batch.tensors:
        raise KeyError("GRPO requires tensor key 'rewards' on the batch.")
    rewards = _sequence_rewards(batch)
    g = config.algorithm.grpo.num_generations
    if rewards.shape[0] % g != 0:
        raise ValueError(
            f"Batch size {rewards.shape[0]} not divisible by num_generations={g}."
        )
    grouped = rewards.to(dtype=torch.float32).view(-1, g)
    if g == 1:
        batch.tensors["advantages"] = torch.zeros_like(grouped).reshape(-1)
        return batch

    others = g - 1
    baseline = (grouped.sum(dim=1, keepdim=True) - grouped) / others
    others_sq = (grouped.square().sum(dim=1, keepdim=True) - grouped.square()) / others
    if others > 1:
        var = (others_sq - baseline.square()) * (others / (others - 1))
        std = var.clamp_min(0.0).sqrt()
    else:
        std = torch.zeros_like(baseline)
    self_mask = torch.eye(g, dtype=torch.bool, device=grouped.device)
    pairs = grouped.unsqueeze(1).expand(-1, g, -1)
    others_min = pairs.masked_fill(self_mask, float("inf")).amin(dim=-1)
    others_max = pairs.masked_fill(self_mask, float("-inf")).amax(dim=-1)
    scale = (std > 0) & (others_min != others_max)

    adv = grouped - baseline
    adv = torch.where(scale, adv / (std + 1e-6), adv)
    batch.tensors["advantages"] = adv.reshape(-1)
    return batch


@register_adv_est("dapo")
def compute_dapo_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """DAPO: group-relative advantages with dynamic sampling and overlong shaping."""
    if "rewards" not in batch.tensors:
        raise KeyError("DAPO requires tensor key 'rewards' on the batch.")
    rewards = _sequence_rewards(batch)

    cfg = config.algorithm.dapo
    g = cfg.num_generations
    if rewards.shape[0] % g != 0:
        raise ValueError(
            f"Batch size {rewards.shape[0]} not divisible by num_generations={g}."
        )

    ob = getattr(cfg, "overlong_buffer", None)
    if ob is not None and getattr(ob, "enable", False):
        lengths = batch.meta.get("response_lengths")
        if lengths is not None:
            max_resp = int(getattr(cfg, "max_resp_len", 0)) or int(
                config.policy.max_response_length
            )
            penalty = overlong_buffer_penalty(
                lengths,
                max_resp_len=max_resp,
                buffer_len=int(ob.len),
                penalty_factor=float(ob.penalty_factor),
            ).to(device=rewards.device)
            if penalty.shape[0] == rewards.shape[0]:
                rewards = rewards.to(dtype=torch.float32) + penalty
    elif cfg.overlong_reward_shaping:
        rewards = _apply_overlong_shaping(
            rewards,
            batch,
            max_len=int(config.policy.max_total_sequence_length),
            penalty=float(batch.meta.get("overlong_penalty", 1.0)),
        )

    grouped = rewards.view(-1, g)
    std = grouped.std(dim=1, unbiased=False)

    if cfg.dynamic_sampling:
        keep = std > 1e-6
        # A shard can contain only constant groups while another has signal.
        # Fall back only when the entire rollout would otherwise be empty.
        any_kept = keep.any().int()
        if batch.meta.get("balanced_data_parallel"):
            torch.distributed.all_reduce(any_kept, op=torch.distributed.ReduceOp.MAX)
        if not any_kept:
            logger.warning("DAPO dynamic sampling removed all groups; keeping all.")
            keep = torch.ones_like(keep, dtype=torch.bool)
        row_mask = keep.unsqueeze(-1).expand(-1, g).reshape(-1)
    else:
        row_mask = torch.ones(rewards.shape[0], dtype=torch.bool, device=rewards.device)

    mean = grouped.mean(dim=1, keepdim=True)
    adv = grouped - mean
    if getattr(cfg, "norm_adv_by_std", True):
        adv = adv / grouped.std(dim=1, keepdim=True).clamp_min(1e-8)
    adv_flat = adv.reshape(-1)

    batch.tensors["advantages"] = adv_flat
    batch.tensors["dapo_sample_mask"] = row_mask.to(dtype=torch.float32)
    if adv_flat.numel() > 0:
        logger.info(
            "NaN-DEBUG DAPO advantages: active_frac=%.4f, adv nan=%d inf=%d "
            "min=%.4f max=%.4f mean=%.4f, rewards min=%.4f max=%.4f mean=%.4f, "
            "std min=%.6f max=%.6f",
            float(row_mask.float().mean().cpu()),
            adv_flat.isnan().sum().item(),
            adv_flat.isinf().sum().item(),
            adv_flat.min().item(),
            adv_flat.max().item(),
            adv_flat.mean().item(),
            rewards.min().item(),
            rewards.max().item(),
            rewards.mean().item(),
            std.min().item(),
            std.max().item(),
        )
    else:
        logger.warning(
            "DAPO advantages: adv_flat is empty (batch_size=%d, num_gen=%d)",
            rewards.shape[0],
            g,
        )
    return batch


@register_adv_est("gae")
def compute_gae_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """Generalized Advantage Estimation (GAE-Lambda) for PPO."""
    if "values" not in batch.tensors:
        raise KeyError("GAE requires critic 'values' tensor [B, T].")
    if "rewards" not in batch.tensors:
        raise KeyError("GAE requires 'rewards' (scalar or token-level).")

    values = batch.tensors["values"]
    # Prefer response_mask, fall back to attention_mask
    mask = _response_mask_from_batch(batch, values.shape[-1])
    if mask is None:
        raise KeyError("GAE requires 'response_mask' or 'attention_mask' for masking.")
    mask_f = mask.to(dtype=torch.float32)
    rewards = batch.tensors["rewards"]

    if rewards.dim() == 1 or (rewards.dim() == 2 and rewards.shape[-1] == 1):
        token_rewards = _scalar_rewards_to_token_rewards(
            rewards.squeeze(-1) if rewards.dim() == 2 else rewards, mask
        )
    else:
        token_rewards = rewards.to(dtype=values.dtype)
        if token_rewards.shape != values.shape:
            raise ValueError(
                f"Token rewards shape {tuple(token_rewards.shape)} != "
                f"values {tuple(values.shape)}."
            )

    cfg = config.algorithm.ppo
    adv, ret = _gae_returns(
        token_rewards,
        values,
        mask_f,
        gamma=float(cfg.discount),
        lam=float(cfg.gae_lambda),
    )
    batch.tensors["advantages"] = adv
    batch.tensors["returns"] = ret
    if logger.isEnabledFor(logging.DEBUG):
        mb = mask.bool()
        adv_mean = float((adv * mask_f).sum() / mask_f.sum().clamp(min=1.0))
        adv_std = float(torch.std(adv[mb])) if int(mask_f.sum()) > 0 else 0.0
        logger.debug("GAE: adv_mean=%.6f adv_std=%.6f", adv_mean, adv_std)
    return batch


@register_adv_est("reinforce_plus_plus")
def compute_reinforce_plus_plus_advantage(
    batch: DataProto, config: AtomRLConfig
) -> DataProto:
    """REINFORCE++ with discounted cumulative returns and masked whitening."""
    if "rewards" not in batch.tensors:
        raise KeyError("REINFORCE++ requires tensor key 'rewards' on the batch.")

    rewards = batch.tensors["rewards"]
    if rewards.dim() > 1:
        rewards = rewards.squeeze(-1)

    response_mask = _response_mask_from_batch(batch)
    if response_mask is None:
        raise KeyError("REINFORCE++ requires 'response_mask' or 'attention_mask'.")
    response_mask_f = response_mask.to(dtype=torch.float32)

    gamma = float(config.algorithm.ppo.discount)

    # Scalar scores belong to the final valid token. With KL shaping the
    # trainer has already scattered them and applied a penalty at each token.
    if rewards.ndim == 1:
        rewards = _scalar_rewards_to_token_rewards(rewards, response_mask)
    returns = rewards.new_zeros(response_mask.shape)
    running = rewards.new_zeros(response_mask.size(0))
    for step in range(response_mask.size(1) - 1, -1, -1):
        valid = response_mask[:, step]
        # A filtered position neither contributes a reward nor discounts the carry.
        running = torch.where(valid, rewards[:, step] + gamma * running, running)
        returns[:, step] = torch.where(valid, running, 0.0)

    # Apply masked whitening (zero-mean, unit-var within response_mask)
    advantages = _masked_whiten(returns, response_mask_f, distributed=_sharded(batch))

    batch.tensors["advantages"] = advantages
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "REINFORCE++ advantages: mean=%.6f std=%.6f",
            advantages[response_mask].mean().item() if response_mask.any() else 0.0,
            advantages[response_mask].std().item() if response_mask.any() else 0.0,
        )
    return batch


@register_adv_est("rloo")
def compute_rloo_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """Leave-one-out baseline (RLOO) advantage estimation."""
    if "rewards" not in batch.tensors:
        raise KeyError("RLOO requires tensor key 'rewards' on the batch.")

    rewards = _sequence_rewards(batch)

    # Determine num_generations from meta or config
    g = batch.meta.get("num_generations", config.algorithm.grpo.num_generations)
    if rewards.shape[0] % g != 0:
        raise ValueError(
            f"Batch size {rewards.shape[0]} not divisible by num_generations={g}."
        )

    response_mask = _response_mask_from_batch(batch)
    if response_mask is None:
        raise KeyError("RLOO requires 'response_mask' or 'attention_mask'.")
    response_mask_f = response_mask.to(dtype=torch.float32)

    # Group by prompt: [num_prompts, g]
    grouped = rewards.view(-1, g)
    # Leave-one-out: for each sample, baseline = (group_sum - self) / (N - 1)
    # advantage = reward - baseline = reward * N/(N-1) - group_mean * N/(N-1)
    #           = N/(N-1) * (reward - group_mean)
    #
    # Equivalently: score - (sum - score) / (N - 1)
    #             = score - sum/(N-1) + score/(N-1)
    #             = score * N/(N-1) - sum/(N-1)
    group_sum = grouped.sum(dim=1, keepdim=True)
    n = float(g)
    # baseline_i = (group_sum - score_i) / (N - 1)
    # advantage_i = score_i - baseline_i
    advantages_grouped = rewards.view(-1, g) - (group_sum - grouped) / (n - 1.0)
    adv_flat = advantages_grouped.reshape(-1)

    # Scatter to token level and apply masked whitening
    # Expand [B] -> [B, T] using response_mask
    adv_tokens = adv_flat.unsqueeze(-1) * response_mask_f
    advantages = _masked_whiten(
        adv_tokens, response_mask_f, distributed=_sharded(batch)
    )

    batch.tensors["advantages"] = advantages
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "RLOO advantages: mean=%.6f std=%.6f",
            adv_flat.mean().item(),
            adv_flat.std().item(),
        )
    return batch


# ---------------------------------------------------------------------------
# Helpers for group-based estimators
# ---------------------------------------------------------------------------


def _get_group_index(batch: DataProto, config: AtomRLConfig) -> np.ndarray:
    """Build per-sample group index from num_generations."""
    g = batch.meta.get("num_generations", config.algorithm.grpo.num_generations)
    bs = next(iter(batch.tensors.values())).shape[0]
    return np.arange(bs) // g


# ---------------------------------------------------------------------------
# New estimators  (verl/trainer/ppo/core_algos.py L334-865)
# ---------------------------------------------------------------------------


@register_adv_est("grpo_vectorized")
def compute_grpo_vectorized_advantage(
    batch: DataProto, config: AtomRLConfig
) -> DataProto:
    """Vectorized GRPO with optional Dr.GRPO mode.
    (verl/trainer/ppo/core_algos.py L334-358)
    """
    rewards = _sequence_rewards(batch)
    cfg = config.algorithm.grpo
    g = cfg.num_generations
    grouped = rewards.view(-1, g)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-8)

    norm_by_std = batch.meta.get("norm_adv_by_std_in_grpo", True)
    if norm_by_std:
        adv = (grouped - mean) / std
    else:
        adv = grouped - mean

    mask = _response_mask_from_batch(batch)
    adv_flat = adv.reshape(-1)
    if mask is not None and mask.dim() > 1:
        batch.tensors["advantages"] = adv_flat.unsqueeze(-1) * mask.float()
    else:
        batch.tensors["advantages"] = adv_flat
    return batch


@register_adv_est("gdpo")
def compute_gdpo_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """GDPO: Group reward-Decoupled normalization (arxiv 2601.05242).
    Normalizes each reward dimension independently before aggregation.
    (verl/trainer/ppo/core_algos.py L361-468)
    """
    rewards = _sequence_rewards(batch)
    cfg = config.algorithm.grpo
    g = cfg.num_generations

    mask = _response_mask_from_batch(batch)

    # _sequence_rewards keeps the score of a response with no accepted token;
    # its scattered token rewards would sum to 0 and shift its group's stats.
    s = rewards.sum(dim=-1) if rewards.dim() > 1 else rewards
    grouped = s.view(-1, g)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-8)
    normed = ((grouped - mean) / std).reshape(-1)

    if mask is not None and mask.dim() > 1:
        mask_f = mask.float()
        advantages = normed.unsqueeze(-1) * mask_f
        advantages = (
            _masked_whiten(advantages, mask_f, distributed=_sharded(batch)) * mask_f
        )
    else:
        advantages = normed
    batch.tensors["advantages"] = advantages
    return batch


@register_adv_est("grpo_passk")
def compute_grpo_passk_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """Pass@K variant: only best response per group gets advantage.
    (verl/trainer/ppo/core_algos.py L471-530, arxiv 2503.19595)
    """
    rewards = _sequence_rewards(batch)
    index = _get_group_index(batch, config)

    scores = rewards.clone()
    advantages = torch.zeros_like(scores)
    id2scores: dict[int, list] = defaultdict(list)
    id2indices: dict[int, list] = defaultdict(list)

    with torch.no_grad():
        for i in range(scores.shape[0]):
            id2scores[index[i]].append(scores[i])
            id2indices[index[i]].append(i)

        for idx, group_scores in id2scores.items():
            r = torch.stack(group_scores)
            if r.numel() < 2:
                continue
            topk, topk_idx = torch.topk(r, 2)
            i_max = id2indices[idx][topk_idx[0].item()]
            adv = topk[0] - topk[1]
            std = torch.std(r).clamp_min(1e-8)
            advantages[i_max] = adv / std

    mask = _response_mask_from_batch(batch)
    if mask is not None and mask.dim() > 1:
        batch.tensors["advantages"] = advantages.unsqueeze(-1) * mask.float()
    else:
        batch.tensors["advantages"] = advantages
    return batch


@register_adv_est("reinforce_plus_plus_baseline")
def compute_reinforce_pp_baseline_advantage(
    batch: DataProto, config: AtomRLConfig
) -> DataProto:
    """RF++ with group baseline subtraction and whitening.
    (verl/trainer/ppo/core_algos.py L533-584, arxiv 2501.03262)
    """
    rewards = _sequence_rewards(batch)
    index = _get_group_index(batch, config)
    mask = _response_mask_from_batch(batch)
    mask_f = mask.float() if mask is not None else None

    scores = rewards.clone()
    id2score: dict[int, list] = defaultdict(list)
    id2mean: dict[int, Tensor] = {}

    with torch.no_grad():
        for i in range(scores.shape[0]):
            id2score[index[i]].append(scores[i])
        for idx, group_scores in id2score.items():
            if len(group_scores) <= 1:
                id2mean[idx] = torch.tensor(0.0, device=scores.device)
            else:
                id2mean[idx] = torch.mean(torch.stack(group_scores))
        for i in range(scores.shape[0]):
            scores[i] = scores[i] - id2mean[index[i]]

        if mask_f is not None and mask_f.dim() > 1:
            adv = scores.unsqueeze(-1).expand_as(mask_f) * mask_f
            adv = _masked_whiten(adv, mask_f, distributed=_sharded(batch)) * mask_f
        else:
            adv = scores

    batch.tensors["advantages"] = adv
    return batch


@register_adv_est("remax")
def compute_remax_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """ReMax with reward baseline subtraction.
    (verl/trainer/ppo/core_algos.py L732-765, arxiv 2310.10505)
    """
    rewards = batch.tensors["rewards"]
    mask = _response_mask_from_batch(batch)
    if rewards.dim() == 1:
        rewards = rewards.unsqueeze(-1)
    if mask is None:
        mask = torch.ones_like(rewards, dtype=torch.bool)
    else:
        # Preserve the promotion from multiplying by the float response mask.
        rewards = rewards.to(torch.promote_types(rewards.dtype, torch.float32))

    with torch.no_grad():
        # A scalar terminal reward contributes to every valid token, even
        # when the rollout guard removed tokens inside the response.
        if rewards.size(-1) == 1:
            returns = rewards.expand_as(mask)
        else:
            valid_rewards = rewards.masked_fill(~mask, 0)
            returns = valid_rewards.flip(-1).cumsum(-1).flip(-1)
        returns = returns.masked_fill(~mask, 0)
        baselines = batch.tensors.get("reward_baselines")
        adjusted = returns if baselines is None else returns - baselines.reshape(-1, 1)
        advantages = adjusted.masked_fill(~mask, 0)

    batch.tensors["advantages"] = advantages
    batch.tensors["returns"] = returns
    return batch


@register_adv_est("opo")
def compute_opo_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """OPO length-weighted baseline (arxiv 2505.23585).
    (verl/trainer/ppo/core_algos.py L639-690)
    """
    rewards = _sequence_rewards(batch)
    index = _get_group_index(batch, config)
    mask = _response_mask_from_batch(batch)
    resp_len = (
        mask.float().sum(dim=-1)
        if mask is not None and mask.dim() > 1
        else torch.ones_like(rewards)
    )

    scores = rewards.clone()
    id2score: dict[int, list] = defaultdict(list)
    id2len: dict[int, list] = defaultdict(list)
    id2bsl: dict[int, Tensor] = {}

    with torch.no_grad():
        for i in range(scores.shape[0]):
            id2score[index[i]].append(scores[i])
            id2len[index[i]].append(resp_len[i])
        for idx, group_scores in id2score.items():
            if len(group_scores) <= 1:
                id2bsl[idx] = torch.tensor(0.0, device=scores.device)
            else:
                st = torch.stack(group_scores)
                lt = torch.stack(id2len[idx])
                id2bsl[idx] = (lt * st).sum() / lt.sum().clamp(min=1)
        for i in range(scores.shape[0]):
            scores[i] = scores[i] - id2bsl[index[i]]

    if mask is not None and mask.dim() > 1:
        batch.tensors["advantages"] = scores.unsqueeze(-1) * mask.float()
    else:
        batch.tensors["advantages"] = scores
    return batch


@register_adv_est("gpg")
def compute_gpg_advantage(batch: DataProto, config: AtomRLConfig) -> DataProto:
    """GPG advantage with alpha scaling.
    (verl/trainer/ppo/core_algos.py L768-828)
    """
    rewards = _sequence_rewards(batch)
    index = _get_group_index(batch, config)
    mask = _response_mask_from_batch(batch)

    scores = rewards.clone()
    id2score: dict[int, list] = defaultdict(list)
    id2mean: dict[int, Tensor] = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        population = bsz
        m = torch.count_nonzero(scores)
        if batch.meta.get("balanced_data_parallel"):
            torch.distributed.all_reduce(m)
            population = batch.meta["global_batch_size"]
        alpha = float(population) / max(int(m.item()), 1)

        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx, group_scores in id2score.items():
            if len(group_scores) <= 1:
                id2mean[idx] = torch.tensor(0.0, device=scores.device)
            else:
                id2mean[idx] = torch.mean(torch.stack(group_scores))
        for i in range(bsz):
            scores[i] = alpha * (scores[i] - id2mean[index[i]])

    if mask is not None and mask.dim() > 1:
        batch.tensors["advantages"] = scores.unsqueeze(-1) * mask.float()
    else:
        batch.tensors["advantages"] = scores
    return batch


@register_adv_est("rloo_vectorized")
def compute_rloo_vectorized_advantage(
    batch: DataProto, config: AtomRLConfig
) -> DataProto:
    """Vectorized RLOO advantage estimation.
    (verl/trainer/ppo/core_algos.py L831-865)
    """
    rewards = _sequence_rewards(batch)
    index = _get_group_index(batch, config)
    mask = _response_mask_from_batch(batch)

    with torch.no_grad():
        inv = torch.from_numpy(np.unique(index, return_inverse=True)[1]).to(
            rewards.device
        )
        c = torch.bincount(inv)[inv].float()
        group_sum = torch.zeros(
            inv.max() + 1, device=rewards.device, dtype=rewards.dtype
        )
        group_sum.scatter_add_(0, inv, rewards)
        adv = ((c * rewards - group_sum[inv]) / (c - 1).clamp_min(1)) * (c > 1)

    if mask is not None and mask.dim() > 1:
        batch.tensors["advantages"] = adv.unsqueeze(-1) * mask.float()
    else:
        batch.tensors["advantages"] = adv
    return batch
