#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Write an EPLB placement file from recorded expert counts (CPU only).

Reads the npz files $ATOM_EXPERT_COUNTS_DIR writes (counts int16
[n, layers, experts] and one run label per forward) from one or more
directories, averages the forwards in which the own rank decodes (a
`<tokens>d*` entry in the label's dp=[...]), and places the experts over
EP_SIZE ranks with ATOM's rebalance_experts. Serve it with
--eplb-enable --eplb-config '{"placement_file": OUT, "static": true,
"num_redundant_experts": R}'.

Policies that use per-step loads (emax) also get samples: the global steps in
which every DP rank decodes (all of dp=[...] is `d`), each the sum of the ranks'
counts of that step, scaled to --samples-tokens tokens. A step is the i-th
record of every rank, so each directory must hold one run.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import torch

from atom.model_ops.eplb import rebalance_experts, resolve_placement_policy

EP_SIZE = 8  # Kimi-K3 decode: DP8 EP8
OWN_RANK_DECODES = re.compile(r"dp=\[[^\]]*\b\d+d\*")


def mean_decode_counts(dirs: list[str], num_layers: int) -> tuple[np.ndarray, int]:
    """[num_layers, experts] mean counts over the own-rank decode forwards."""
    total, used = None, 0
    for path in sorted(p for d in dirs for p in glob.glob(os.path.join(d, "*.npz"))):
        with np.load(path) as z:
            keep = np.array([bool(OWN_RANK_DECODES.search(s)) for s in z["label"]])
            if not keep.any():
                continue
            counts = z["counts"][keep]
        if counts.shape[1] > num_layers:
            raise SystemExit(f"{path}: {counts.shape[1]} layers > --layers")
        if total is None:
            total = np.zeros((num_layers, counts.shape[2]), dtype=np.float64)
        total[: counts.shape[1]] += counts.sum(axis=0, dtype=np.float64)
        used += int(keep.sum())
    if not used:
        raise SystemExit(f"no own-rank decode forwards in {dirs}")
    return total / used, used


def decode_step_samples(
    dirs: list[str], num_layers: int, tokens: int, max_samples: int
) -> np.ndarray:
    """[steps, num_layers, experts]: all-decode global steps, scaled to `tokens`."""
    out = []
    for d in dirs:
        records: dict[int, list] = {}
        for path in sorted(
            glob.glob(os.path.join(d, "dp*_*.npz")),
            key=lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))],
        ):
            rank = int(re.match(r"dp(\d+)_", os.path.basename(path)).group(1))
            with np.load(path) as z:
                records.setdefault(rank, []).extend(zip(z["label"], z["counts"]))
        for i in range(min((len(v) for v in records.values()), default=0)):
            step = [records[r][i] for r in sorted(records)]
            keys = {
                re.sub(r"\*", "", m.group(0))
                for m in (re.search(r"dp=\[[^\]]*\]", lab) for lab, _ in step)
                if m
            }
            if len(keys) != 1 or len(step) != EP_SIZE:
                continue
            entries = re.findall(r"(\d+)([a-z])", keys.pop())
            if not entries or any(kind != "d" for _, kind in entries):
                continue
            total = np.zeros((num_layers, step[0][1].shape[1]), dtype=np.float64)
            for _, c in step:
                total[: c.shape[0]] += c
            out.append(total * (tokens / sum(int(t) for t, _ in entries)))
    if not out:
        raise SystemExit(f"no all-decode global steps in {dirs}")
    idx = np.linspace(0, len(out) - 1, min(max_samples, len(out))).round().astype(int)
    return np.stack(out)[idx]


def busiest_rank_excess_ms(p2l: torch.Tensor, samples: torch.Tensor) -> float:
    """emax's objective on the samples, R = 0: per step and MoE layer, the busiest
    rank's cost minus the mean rank's (0.36 us per M-tile + 15.5 us per 1000
    rows), summed over layers, averaged over steps, in ms."""
    gpu = torch.empty_like(p2l, dtype=torch.long)
    gpu.scatter_(
        1,
        p2l.long(),
        torch.arange(p2l.shape[1]).expand_as(p2l) // (p2l.shape[1] // EP_SIZE),
    )
    x = samples.double()
    unit = 15.5e-3 * x + 0.36 * torch.ceil(x / 128)  # [steps, layers, experts]
    cost = torch.zeros(*x.shape[:2], EP_SIZE, dtype=x.dtype).scatter_add_(
        2, gpu.unsqueeze(0).expand_as(x), unit
    )
    return float((cost.max(2).values - cost.mean(2)).sum(1).mean()) / 1e3


def balancedness(p2l: torch.Tensor, weight: torch.Tensor) -> float:
    """Per-rank mean/max load, averaged over the layers with load, when each
    expert's load is split evenly over its replicas."""
    idx = p2l.long()
    replicas = torch.zeros_like(weight).scatter_add_(
        1, idx, torch.ones_like(idx, dtype=weight.dtype)
    )
    per_rank = (weight / replicas).gather(1, idx).view(len(p2l), EP_SIZE, -1).sum(-1)
    peak = per_rank.max(1).values
    loaded = peak > 0
    return float((per_rank.mean(1)[loaded] / peak[loaded]).mean())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dirs", nargs="+", help="directories of expert-count npz files")
    ap.add_argument(
        "--num-redundant", type=int, default=0, help="R, a multiple of EP_SIZE"
    )
    ap.add_argument("--policy", default="naive", help="ATOM EPLB placement policy")
    ap.add_argument(
        "--layers", type=int, default=93, help="rows: the model's num_hidden_layers"
    )
    ap.add_argument("--out", required=True, help="placement file (.json or .pt)")
    ap.add_argument(
        "--samples-tokens",
        type=int,
        default=2520,
        help="emax: scale every sample step to this many tokens (c512 DSpark k=4: 2520)",
    )
    ap.add_argument(
        "--max-samples", type=int, default=256, help="emax: sample steps, evenly spaced"
    )
    args = ap.parse_args()
    if not args.out.endswith((".json", ".pt")):
        raise SystemExit("--out must end in .json or .pt")

    mean, used = mean_decode_counts(args.dirs, args.layers)
    weight = torch.from_numpy(mean).float()
    num_logical = weight.shape[1]
    num_physical = num_logical + args.num_redundant
    policy = resolve_placement_policy(args.policy)
    samples = None
    if getattr(policy, "uses_samples", False):
        samples = torch.from_numpy(
            decode_step_samples(
                args.dirs, args.layers, args.samples_tokens, args.max_samples
            )
        )
        print(f"{len(samples)} all-decode sample steps")
    p2l, _, _ = rebalance_experts(
        weight,
        num_physical=num_physical,
        num_groups=1,
        num_nodes=1,
        num_gpus=EP_SIZE,
        enable_hierarchical=False,
        policy=policy,
        samples=samples,
    )
    if args.out.endswith(".json"):
        with open(args.out, "w") as f:
            json.dump({"physical_to_logical_map": p2l.tolist()}, f)
    else:
        torch.save({"physical_to_logical_map": p2l}, args.out)

    trivial = (
        torch.arange(num_physical, dtype=torch.int32)
        .remainder(num_logical)
        .expand(args.layers, -1)
    )
    print(
        f"{args.out}: {args.layers} x {num_physical} slots ({num_logical} experts + "
        f"{args.num_redundant} redundant, policy={args.policy}) from {used} own-rank "
        f"decode forwards; in-sample rank balancedness (mean/max, layer average) "
        f"trivial {balancedness(trivial, weight):.4f} -> {balancedness(p2l, weight):.4f}"
    )
    if samples is not None and num_physical == num_logical:
        print(
            "in-sample busiest-rank excess (emax objective, ms/step): trivial "
            f"{busiest_rank_excess_ms(trivial, samples):.2f} -> "
            f"{busiest_rank_excess_ms(p2l, samples):.2f}"
        )


if __name__ == "__main__":
    main()
