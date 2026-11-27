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
    args = ap.parse_args()
    if not args.out.endswith((".json", ".pt")):
        raise SystemExit("--out must end in .json or .pt")

    mean, used = mean_decode_counts(args.dirs, args.layers)
    weight = torch.from_numpy(mean).float()
    num_logical = weight.shape[1]
    num_physical = num_logical + args.num_redundant
    p2l, _, _ = rebalance_experts(
        weight,
        num_physical=num_physical,
        num_groups=1,
        num_nodes=1,
        num_gpus=EP_SIZE,
        enable_hierarchical=False,
        policy=resolve_placement_policy(args.policy),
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


if __name__ == "__main__":
    main()
