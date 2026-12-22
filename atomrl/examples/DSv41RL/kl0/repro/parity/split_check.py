# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Count cross-prefill continuations independently from the per-row score differences."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch


def count(logpart, run, step):
    schedules = re.findall(
        r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([^\]]+)\], new: \[([^\]]+)\]",
        logpart,
    )
    split = []
    admitted = 0
    for size, n, done, new in schedules:
        a = [int(t) for t in done.split(",")]
        b = [int(t) for t in new.split(",")]
        assert len(a) == len(b) == int(size) and sum(b) == int(n)
        split.extend((k + v) for k, v in zip(a, b) if k)
        admitted += a.count(0)
    assert admitted == 1024, (step, admitted)
    mismatches = []
    pos0 = []
    old_disagree = 0
    for rk in range(8):
        d = torch.load(
            run / f"trace/step{step:02d}-rank{rk:02d}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        for row in d["rows"]:
            mask = row["mask"]
            first = int(mask.int().argmax())
            delta = (
                row["update"].view(torch.int32) != row["rollout"].view(torch.int32)
            ) & mask
            old_disagree += int(
                (
                    (row["update"].view(torch.int32) != row["old"].view(torch.int32))
                    & mask
                ).sum()
            )
            if bool(delta.any()):
                mismatches.append(first + 1)
            if bool(delta[first]):
                pos0.append(first + 1)
    return {
        "step": step,
        "schedules": len(schedules),
        "admitted": admitted,
        "max_prefill_tokens": max(int(r[1]) for r in schedules),
        "cross_prefill_lengths": sorted(split),
        "affected_rows": len(mismatches),
        "mismatch_lengths": sorted(mismatches) if len(mismatches) <= 32 else None,
        "affected_first_token": len(pos0),
        "old_update_differences": old_disagree,
        "lengths_match": Counter(mismatches) == Counter(split),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    assert (root / "exit").read_text().strip() == "exit=0"
    log = (root / "train.log").read_text(errors="replace")
    parts = log.split("trainer.callbacks: step=")
    assert len(parts) == 5
    result = [count(part, root, i) for i, part in enumerate(parts[:-1], 1)]
    print(json.dumps(result, indent=2))
    with (root / "split.json").open("x") as f:
        json.dump(result, f, indent=2)
