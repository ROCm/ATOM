# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer-compatible scoring without importing the GPU runtime."""

import logging

import torch

logger = logging.getLogger("atomrl.alignment.decode")


def aligned_score_rows(logits, rows, ids, k):
    """Use the trainer's FP32 log_softmax to match its rounding exactly."""
    # Only a complete ordered plan with matching contiguous logits passes None.
    # Normalize across every vocabulary shard of the LM head.
    selected = logits if rows is None else logits[rows]
    selected = selected.flatten(1).float()
    log_probs = torch.log_softmax(selected, dim=-1)
    token_logits = selected.gather(-1, ids[:, None])
    ranks = (selected > token_logits).sum(-1).to(torch.int32) + 1
    values = log_probs.gather(-1, ids[:, None])
    if k:
        top_ids = torch.topk(selected, k, dim=-1).indices
        values = torch.cat((values, log_probs.gather(-1, top_ids)), dim=-1)
        candidates = top_ids.to(torch.int32)
    else:
        candidates = torch.empty(
            (ids.shape[0], 0), device=logits.device, dtype=torch.int32
        )
    return values, candidates, ranks


def _patch_score_rows(module) -> None:
    """Install the trainer-compatible scorer once on ATOM's logprob module."""
    if getattr(module._score_rows, "_atomrl_log_softmax", False):
        return

    aligned_score_rows._atomrl_log_softmax = True
    module._score_rows = aligned_score_rows
    logger.info("aligned decode scores sampled tokens with float32 log_softmax")
