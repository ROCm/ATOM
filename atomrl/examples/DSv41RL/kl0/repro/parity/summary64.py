# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Aggregate one trace per rank, separate original train metrics and raw independent deltas."""

import hashlib
import json
import re
import sys
from pathlib import Path

import torch


def equal_stats(a, b):
    assert a.shape == b.shape and a.numel() > 0
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = a.double() - b.double()
    nz = d.ne(0)
    raw = d.expm1() - d
    clamped = (d.clamp(-10, 10).exp() - 1) - d
    bits = None
    if a.dtype == b.dtype:
        av = a.contiguous().view(torch.uint8).reshape(len(a), -1)
        bv = b.contiguous().view(torch.uint8).reshape(len(b), -1)
        bits = int((av != bv).any(1).sum())
    return {
        "dtypes": [str(a.dtype), str(b.dtype)],
        "k1": float(d.mean()),
        "k3_raw": float(raw.mean()),
        "k3_native_formula": float(clamped.mean()),
        "clipped": int((d.abs() > 10).sum()),
        "abs_mean": float(d.abs().mean()),
        "abs_max": float(d.abs().max()),
        "nonzero": int(nz.sum()),
        "bitwise_nonzero": bits,
        "valid": len(a),
    }


def native_metrics(root):
    out = {}
    with (root / "train.log").open(errors="replace") as stream:
        for line in stream:
            found = re.search(r"trainer.callbacks: step=(\d+) (.*)", line)
            if not found:
                continue
            metrics = dict(k.split("=", 1) for k in found.group(2).split() if "=" in k)
            out[int(found.group(1))] = {
                k: float(metrics[k])
                for k in [
                    "rollout_corr/kl",
                    "mismatch/k3_kl",
                    "mismatch/abs_diff",
                    "actor/grad_norm",
                    "actor/lr",
                    "timing_s/step",
                    "timing_s/gen",
                    "timing_s/old_log_prob",
                    "timing_s/update_actor",
                    "timing_s/update_weights",
                ]
                if k in metrics
            }
    return out


def read_step(root, step, num_rows=64):
    batches = []
    h = hashlib.sha256()
    changes = []
    for rank in range(8):
        obj = torch.load(
            root / f"trace/step{step:02d}-rank{rank:02d}.pt",
            weights_only=True,
            map_location="cpu",
        )
        assert (obj["rank"], obj["step"]) == (rank, step)
        assert (
            obj["success"]
            and obj["temperature"] == 1.0
            and 0 < float(obj["grad_norm"]) < float("inf")
        )
        assert obj["rows"] and [b["r"] for b in obj["rows"]] == list(
            range(len(obj["rows"]))
        )
        for b in obj["rows"]:
            m = b["mask"]
            assert m.dtype == torch.bool and m.ndim == 1 and m.any()
            assert all(
                b[k].shape == m.shape for k in ("token", "rollout", "old", "update")
            )
            h.update(b["token"].numpy().tobytes())
            h.update(m.numpy().tobytes())
        batches.extend(obj["rows"])
        changes.append(obj["changed"])
    assert len(batches) == num_rows
    gather = lambda key: torch.cat([b[key][b["mask"]] for b in batches])
    a, t, g = map(gather, ("rollout", "old", "update"))
    stats = native_metrics(root)[step]
    result = {
        "step": step,
        "rows": len(batches),
        "digest": h.hexdigest(),
        "changed_lora_B": changes,
        "native": stats,
        "rollout_vs_update": equal_stats(a, g),
        "rollout_vs_old": equal_stats(a, t),
        "old_vs_update": equal_stats(t, g),
    }
    result["exact"] = bool(
        all(changes)
        and stats["actor/lr"] > 0
        and stats["actor/grad_norm"] > 0
        and stats["mismatch/k3_kl"] == 0
        and stats["rollout_corr/kl"] == 0
        and stats["mismatch/abs_diff"] == 0
        and all(
            result[k]["nonzero"] == 0
            and result[k]["bitwise_nonzero"] == 0
            and result[k]["k3_raw"] == 0
            for k in ("rollout_vs_update", "rollout_vs_old")
        )
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    root = Path(sys.argv[1])
    count = int(sys.argv[2])
    res = [read_step(root, i + 1) for i in range(count)]
    assert len({v["digest"] for v in res}) == count
    answer = {"steps": res, "all_exact": count >= 2 and all(v["exact"] for v in res)}
    print(json.dumps(answer, indent=2))
    (root / f"summary-{count}.json").write_text(json.dumps(answer, indent=2) + "\n")
