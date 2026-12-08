# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Bitwise check of a plan against both engines' own loading of the real checkpoint."""

from __future__ import annotations

import os
from typing import Optional

import torch

from mori.pull.torch.apply import apply_plan
from mori.pull.torch.views import apply_view


def verify_plan(plan, src: dict, ranks, single: Optional[dict], world: int) -> dict:
    """Execute every rollout rank's reads locally from the trainers' real tensors; each
    parameter must equal what vLLM's own loader put there (``single`` for one rank,
    else ``ranks``' real dumps), permuted ones after their view."""
    res = {
        "params": 0,
        "equal": 0,
        "mismatch": [],
        "coverage_short": [],
        "not_planned": [],
        "views": 0,
        "views_equal": 0,
    }
    dst_col = plan.col("dst_rank")
    for d in range(int(plan.meta["n_dst"])):
        ref = single if ranks is None else ranks.real_params(d % world)
        mine = [
            plan.dst_names[q]
            for q in sorted(set(plan.col("dst_param")[dst_col == d].tolist()))
        ]
        got = {n: torch.zeros_like(ref[n]) for n in mine}
        written = apply_plan(plan, d, src, got)
        for n in mine:
            res["params"] += 1
            view = plan.meta["views"].get(n)
            if view is not None:
                res["views"] += 1
                got[n] = apply_view(view, got[n].view(-1), torch.empty_like(got[n]))
            if torch.equal(got[n], ref[n]):
                res["views_equal"] += view is not None
                res["equal"] += 1
            else:
                res["mismatch"].append((d, n))
            if written.get(n, 0) != ref[n].numel() * ref[n].element_size():
                res["coverage_short"].append((d, n, written.get(n, 0)))
        res["not_planned"] = sorted(set(res["not_planned"]) | (set(ref) - set(mine)))
        del got, ref
    not_synced = set(plan.meta.get("not_synced") or ())
    res["unplanned"] = [n for n in res["not_planned"] if n not in not_synced][:20]
    res["mismatch"], res["coverage_short"] = (
        res["mismatch"][:20],
        res["coverage_short"][:20],
    )
    return res
