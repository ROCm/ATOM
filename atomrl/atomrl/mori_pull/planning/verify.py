# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Bitwise check of a plan against both engines' own loading of the real checkpoint."""

from __future__ import annotations

import os

import torch
from mori.pull.torch.apply import apply_plan
from mori.pull.torch.views import apply_view


def verify_plan(plan, src: dict, ranks, single: dict | None, world: int) -> dict:
    """Execute every rollout rank's reads locally from the trainers' real tensors; each
    parameter must equal what vLLM's own loader put there (``single`` for one rank,
    else ``ranks``' real dumps), permuted ones after their view and casts after
    rounding out of their source dtype."""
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
    staged = {
        n: getattr(torch, v["cast_from"])
        for n, v in plan.meta["views"].items()
        if "cast_from" in v
    }
    for d in range(int(plan.meta["n_dst"])):
        ref = single if ranks is None else ranks.real_params(d % world)
        mine = [
            plan.dst_names[q]
            for q in sorted(set(plan.col("dst_param")[dst_col == d].tolist()))
        ]
        got = {
            n: torch.zeros(
                ref[n].shape, dtype=staged.get(n, ref[n].dtype), device=ref[n].device
            )
            for n in mine
        }
        written = apply_plan(plan, d, src, got)
        for n in mine:
            res["params"] += 1
            view = plan.meta["views"].get(n)
            pad = int((view or {}).get("padded", 0))
            nbytes = (got[n].numel() - pad) * got[n].element_size()
            if view is not None:
                res["views"] += 1
                got[n] = apply_view(view, got[n].view(-1), torch.empty_like(ref[n]))
            if torch.equal(got[n], ref[n]):
                res["views_equal"] += view is not None
                res["equal"] += 1
            else:
                res["mismatch"].append((d, n))
            if written.get(n, 0) != nbytes:
                res["coverage_short"].append((d, n, written.get(n, 0)))
        derived = [
            (n, v)
            for n, v in plan.meta["views"].items()
            if v.get("src") in got and n in ref
        ]
        for n, view in derived:
            res["params"] += 1
            res["views"] += 1
            filled = apply_view(view, got[view["src"]].reshape(-1))
            if torch.equal(filled.view(ref[n].shape), ref[n]):
                res["views_equal"] += 1
                res["equal"] += 1
            else:
                res["mismatch"].append((d, n))
        mine += [n for n, _ in derived]
        res["not_planned"] = sorted(set(res["not_planned"]) | (set(ref) - set(mine)))
        del got, ref
    not_synced = set(plan.meta.get("not_synced") or ())
    res["unplanned"] = [n for n in res["not_planned"] if n not in not_synced][:20]
    res["mismatch"], res["coverage_short"] = (
        res["mismatch"][:20],
        res["coverage_short"][:20],
    )
    return res


def verify_checkpoint_plan(
    plan, src: dict, groups: list[dict], world: int, model_dir: str
) -> dict:
    """For a plan into checkpoint tensors: each rollout rank's reads, executed locally
    from the trainers' real tensors, must reproduce the real checkpoint on exactly the
    elements that rank's loader reads (``g["ckpt"]``) and write nothing else."""
    from safetensors import safe_open

    group_of = {r: g for g in groups for r in g["ranks"]}
    names = set(plan.dst_names)
    real: dict[str, torch.Tensor] = {}
    for f in sorted(x for x in os.listdir(model_dir) if x.endswith(".safetensors")):
        with safe_open(os.path.join(model_dir, f), framework="pt") as fh:
            for n in fh:
                if n in names:
                    real[n] = fh.get_tensor(n)
    res = {"params": 0, "equal": 0, "mismatch": [], "coverage_short": []}
    dst_col = plan.col("dst_rank")
    for d in range(int(plan.meta["n_dst"])):
        ckpt = group_of[d % world]["ckpt"]
        mine = [
            plan.dst_names[q]
            for q in sorted(set(plan.col("dst_param")[dst_col == d].tolist()))
        ]
        got = {n: torch.zeros_like(real[n]) for n in mine}
        written = apply_plan(plan, d, src, got)
        for n in mine:
            res["params"] += 1
            want = real[n].view(-1)
            read = ckpt.params[n].runs.expand(want.numel()) >= 0
            esize = want.element_size()
            # Compare bytes, so a NaN in the checkpoint equals itself.
            mask = read.repeat_interleave(esize)
            wb = want.view(torch.uint8)
            if torch.equal(
                got[n].view(-1).view(torch.uint8),
                torch.where(mask, wb, torch.zeros_like(wb)),
            ):
                res["equal"] += 1
            else:
                res["mismatch"].append((d, n))
            if written.get(n, 0) != int(read.sum()) * esize:
                res["coverage_short"].append((d, n, written.get(n, 0)))
        del got
    res["mismatch"], res["coverage_short"] = (
        res["mismatch"][:20],
        res["coverage_short"][:20],
    )
    return res
