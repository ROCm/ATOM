# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def prefill_batch(
    rows: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(ids.shape[1] for ids, _, _ in rows)
    return tuple(
        torch.cat([F.pad(t, (0, width - t.shape[1]), value=pad) for t in column])
        for column, pad in zip(zip(*rows, strict=True), (pad_id, 0, 0), strict=True)
    )


def pack_teacher_rows(
    rows: list[dict[str, torch.Tensor]],
    loss_mask: torch.Tensor,
    width: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = [row["input_ids"].numel() for row in rows]
    if not lengths or len(lengths) != loss_mask.shape[0] or sum(lengths) > width:
        raise ValueError(
            f"{len(lengths)} rows of {sum(lengths)} tokens cannot fill a {width}-token pack"
        )
    teacher = {
        key: torch.zeros((1, width, *value.shape[1:]), dtype=value.dtype, device=device)
        for key, value in rows[0].items()
    }
    mask = torch.zeros((1, width), dtype=torch.long, device=device)
    loss = torch.zeros((1, width), dtype=loss_mask.dtype, device=device)
    documents = torch.full((1, width), -1, dtype=torch.long, device=device)
    start = 0
    for doc, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        span = slice(start, start + length)
        for key, value in row.items():
            teacher[key][0, span].copy_(value)
        mask[0, span] = 1
        loss[0, span].copy_(loss_mask[doc, :length])
        documents[0, span] = doc
        start += length
    return teacher, mask, loss, documents


def counted_metrics(
    result: dict[str, torch.Tensor],
) -> tuple[dict[str, float], dict[str, float]]:
    totals = {
        key: float(result[value].detach())
        for key, value in (
            ("loss", "total_loss"),
            ("ce_loss", "ce_loss"),
            ("tv_loss", "tv_loss"),
            ("conf_loss", "conf_loss"),
        )
    }
    counts = dict.fromkeys(totals, 1.0)
    for i, (ce, correct, count) in enumerate(
        zip(
            result["position_ce_sums"].tolist(),
            result["position_correct"].tolist(),
            result["position_counts"].tolist(),
            strict=True,
        )
    ):
        totals[f"step_{i}_loss"] = ce
        totals[f"step_{i}_acc"] = correct
        counts[f"step_{i}_loss"] = counts[f"step_{i}_acc"] = count
    blocks = float(result["block_count"])
    for name in ("accept_len", "eal"):
        totals[name] = float(result[f"{name}_sum"])
        counts[name] = blocks
    return totals, counts
