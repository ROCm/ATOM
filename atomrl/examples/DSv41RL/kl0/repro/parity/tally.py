# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Finish and cross-validate each run, after the driver has released its GPUs."""

import argparse
import hashlib
import json
import os
import statistics
from collections import Counter
from pathlib import Path

import torch
from review import review


def evidence(root, step):
    p = root / f"checked-{step}.json"
    if p.exists():
        doc = json.loads(p.read_text())
        assert doc["run"] == root.name and doc["step"] == step
    else:
        doc = review(root, step)
        write(p, doc)
    return doc


def write(path, doc):
    if path.exists():
        assert json.loads(path.read_text()) == doc
        return
    with path.with_suffix(".partial").open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    os.replace(path.with_suffix(".partial"), path)


def independent(root, doc):
    # Read all rank files afresh. Treat each FP32 value as an integer bit pattern.
    count = 0
    lengths = []
    mismatches = Counter()
    packs = {}
    for rank in range(8):
        step = doc["step"]
        f = root / f"trace/step{step:02d}-rank{rank:02d}.pt"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == doc["rank_digests"][rank]
        payload = torch.load(f, weights_only=True, map_location="cpu", mmap=True)
        assert payload["rank"] == rank and len(payload["rows"]) == 128
        for row in payload["rows"]:
            mask = row["mask"].nonzero().flatten()
            assert len(mask) > 0
            lengths.append(len(mask))
            count += len(mask)
            for l, r in [("rollout", "old"), ("rollout", "update"), ("old", "update")]:
                a = row[l].view(torch.int32)[mask]
                b = row[r].view(torch.int32)[mask]
                mismatches[f"{l}_vs_{r}"] += int((a != b).sum())
    assert count == doc["valid"] and len(lengths) == doc["rows"] == 1024
    for k, v in mismatches.items():
        assert v == doc[k]["bitwise_nonzero"]
    for key, rows in doc["packing"].items():
        packs[key] = {
            "single": sum(r["real_bins"] - r["multi_bins"] for r in rows),
            "multi": sum(r["multi_bins"] for r in rows),
            "max_rows": max(r["max_rows"] for r in rows),
            "dummy": sum(r["dummy_bins"] for r in rows),
            "budget": rows[0]["budget"],
            "padded": sum(r["padded_tokens"] for r in rows),
            "actual": sum(r["real_tokens"] for r in rows),
        }
        assert packs[key]["actual"] == doc["total_tokens"]
    return {
        "step": step,
        "valid": count,
        "mismatches": dict(mismatches),
        "packs": packs,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    root = args.run
    assert (root / "exit").read_text().strip() == "exit=0"
    log = (root / "train.log").read_text(errors="replace")
    assert "RLTrainer.cleanup complete" in log and "AtomRL finished." in log
    assert log.count("trainer.callbacks: step=") == args.steps
    assert len(list((root / "trace").glob("step*-rank*.pt"))) == args.steps * 8
    torch.set_num_threads(3)
    steps = [evidence(root, i) for i in range(1, args.steps + 1)]
    verified = [independent(root, x) for x in steps]
    assert len({x["batch_digest"] for x in steps}) == len(steps)
    assert len({x["prompt_digest"] for x in steps}) == len(steps)
    summary = {
        "run": root.name,
        "exit": 0,
        "steps": args.steps,
        "exact": all(x["exact"] for x in steps),
        "valid": sum(x["valid"] for x in steps),
        "rows": sum(x["rows"] for x in steps),
        "independent": verified,
    }
    print("SUMMARY", root, summary["valid"], summary["exact"], flush=True)
    write(root / "validated.json", summary)
    if args.compare is None:
        return
    other = args.compare
    assert json.loads((other / "validated.json").read_text())["steps"] == len(steps)
    reference = [
        json.loads((other / f"checked-{i}.json").read_text())
        for i in range(1, len(steps) + 1)
    ]
    for a, b in zip(steps, reference):
        assert a["prompt_digest"] == b["prompt_digest"], (
            a["step"],
            "different prompt sets",
        )
        assert a["input_tokens"] == b["input_tokens"]
        assert a["rows"] == b["rows"] == 1024
        assert a["temperature"] == b["temperature"] == 1.0

    def timing(rows):
        sec = lambda x: x["native"]["timing_s/step"]
        warm = rows[1:]
        median = statistics.median
        return {
            "median_s": median(map(sec, warm)),
            "seconds": [sec(x) for x in rows],
            "response_tokens": [x["valid"] for x in rows],
            "total_tokens": [x["total_tokens"] for x in rows],
            "total_tps_per_gpu": sum(x["total_tokens"] for x in warm)
            / (8 * sum(map(sec, warm))),
            "response_tps_per_gpu": sum(x["valid"] for x in warm)
            / (8 * sum(map(sec, warm))),
            "responses_per_second": 1024 * len(warm) / sum(map(sec, warm)),
            "stage_median": {
                k: median(x["native"]["timing_s/" + k] for x in warm)
                for k in ("gen", "old_log_prob", "update_actor", "update_weights")
            },
        }

    base = timing(reference)
    actual = timing(steps)
    output = {
        "baseline": other.name,
        "trial": root.name,
        "measured_steps": [x["step"] for x in steps[1:]],
        "paired_prompt_digests": [x["prompt_digest"] for x in steps],
        "base": base,
        "actual": actual,
        "step_time_increase_pct": 100 * (actual["median_s"] / base["median_s"] - 1),
        "step_rate_loss_pct": 100 * (1 - base["median_s"] / actual["median_s"]),
        "total_throughput_loss_pct": 100
        * (1 - actual["total_tps_per_gpu"] / base["total_tps_per_gpu"]),
        "response_throughput_loss_pct": 100
        * (1 - actual["response_tps_per_gpu"] / base["response_tps_per_gpu"]),
        "reply_length_change_pct": 100
        * (sum(actual["response_tokens"][1:]) / sum(base["response_tokens"][1:]) - 1),
        "historical_step_time_increase_pct": 100 * (actual["median_s"] / 203.0 - 1),
        "all_exact": summary["exact"],
    }
    print("PAIRED", json.dumps(output), flush=True)
    write(root / "paired.json", output)


if __name__ == "__main__":
    main()
