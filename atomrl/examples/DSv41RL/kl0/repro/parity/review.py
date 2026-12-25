# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Verify exactly one completed real DAPO step. No shared driver state, no skipped rows."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import torch
from summary64 import equal_stats


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def parse_line(text, step):
    pattern = rf"trainer\.callbacks: step={step} (.*)"
    match = list(re.finditer(pattern, text))
    assert len(match) == 1, (step, len(match))
    found = match[0]
    values = dict(t.split("=", 1) for t in found.group(1).split() if "=" in t)
    keys = [
        "actor/lr",
        "actor/grad_norm",
        "mismatch/k3_kl",
        "rollout_corr/kl",
        "mismatch/abs_diff",
        "perf/total_num_tokens",
        "response_length/mean",
        "response_length/min",
        "response_length/max",
        "timing_s/gen",
        "timing_s/old_log_prob",
        "timing_s/update_actor",
        "timing_s/update_weights",
        "timing_s/step",
    ]
    native = {k: float(values[k]) for k in keys}
    for k in (
        "actor/perf/max_memory_allocated_gb",
        "actor/perf/max_memory_reserved_gb",
        "response_length/clip_ratio",
        "perf/throughput",
        "timing_s/adv",
    ):
        if k in values:
            native[k] = float(values[k])
    assert all(math.isfinite(v) for v in native.values())
    assert native["actor/grad_norm"] > 0 and native["actor/lr"] == 3e-5
    sync = text[: found.start()].split("trainer.callbacks: step=")[-1]
    n = re.findall(r"Weight sync \(safetensors\): saved (\d+) params", sync)
    workers = re.findall(
        r"ATOMRayServer pid=(\d+).*?load_weights_via_shm: done .*?(\d+) params via SHM",
        sync,
    )
    assert (
        n and n[-1] == "15720" and len({pid for pid, m in workers if m == "15720"}) == 2
    ), (n, workers)
    return native


def pack_record(data, update):
    packs = [p for p in data["packs"] if p["update"] == update]
    actual = [p for p in packs if p["rows"]]
    limit = 10240 if update else 20480
    assert len(packs) > 0 and all(p["budget"] == limit for p in packs)
    assert sorted(r for p in actual for r in p["rows"]) == list(range(128))
    for p in actual:
        assert (
            len(p["lengths"]) == len(p["rows"])
            and 0 < len(p["rows"]) * max(p["lengths"]) <= limit
        )
        assert all(
            int(data["rows"][r]["token"].numel()) + 1 == n
            for r, n in zip(p["rows"], p["lengths"])
        )
    for p in packs:
        if not p["rows"]:
            assert p["lengths"] == [2]
    cap = [len(p["lengths"]) * max(p["lengths"]) for p in actual]
    widths = [len(p["rows"]) for p in actual]
    assert max(widths) > 1
    return {
        "budget": limit,
        "rank": data["rank"],
        "real_bins": len(actual),
        "dummy_bins": len(packs) - len(actual),
        "multi_bins": sum(x > 1 for x in widths),
        "max_rows": max(widths),
        "max_tokens": max(cap),
        "rows": sum(widths),
        "padded_tokens": sum(cap),
        "real_tokens": sum(sum(p["lengths"]) for p in actual),
        "widths": dict(Counter(widths)),
    }


def review(root, step):
    log = (root / "train.log").read_text(errors="replace")
    native = parse_line(log, step)
    pack = {"old": [], "update": []}
    inputs = []
    prompts = Counter()
    responses = []
    row_hashes = []
    files = []
    changes = []
    first = []
    for rank in range(8):
        path = root / f"trace/step{step:02d}-rank{rank:02d}.pt"
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert (data["step"], data["rank"], data["temperature"]) == (step, rank, 1.0)
        assert (
            data["success"]
            and 0 < data["grad_norm"] < float("inf")
            and data["changed"] > 0
        )
        assert [r["r"] for r in data["rows"]] == list(range(128))
        pack["old"].append(pack_record(data, False))
        pack["update"].append(pack_record(data, True))
        assert "wq_a.lora.lora_B" in data["param"]
        changes.append(data["changed"])
        files.append(hashlib.sha256(path.read_bytes()).hexdigest())
        for r in data["rows"]:
            mask = r["mask"]
            assert mask.dtype == torch.bool and mask.ndim == 1 and mask.any()
            start = int(mask.nonzero()[0])
            count = int(mask.sum())
            assert count == len(mask) - start and count <= 2048
            assert r["token"].shape == mask.shape
            seq = torch.cat([torch.tensor([r["first_id"]]), r["token"].long()])
            assert len(seq) <= 4096 and (seq >= 0).all() and (seq < 129280).all()
            prompts[sha(seq[: 1 + start])] += 1
            row_hashes.append(sha(seq))
            responses.append(count)
            scores = []
            for key in ("rollout", "old", "update"):
                v = r[key]
                assert (
                    v.shape == mask.shape
                    and v.dtype == torch.float32
                    and torch.isfinite(v[mask]).all()
                )
                scores.append(v[mask])
            d = (
                (scores[0].view(torch.int32) != scores[2].view(torch.int32))
                .nonzero()
                .flatten()
            )
            if d.numel():
                first.append((int(d[0]) + start + 1, int(d[0]), rank, r["r"]))
            inputs.append(torch.stack(scores))
    assert (
        len(inputs) == 1024
        and all(n % 8 == 0 for n in prompts.values())
        and sum(n // 8 for n in prompts.values()) == 128
    )
    actual = sum(r["real_tokens"] for r in pack["update"])
    assert actual == sum(r["real_tokens"] for r in pack["old"])
    # The callback renders large totals and the mean at six significant digits.
    assert native["perf/total_num_tokens"] in (actual, float(format(actual, ".6g"))), (
        native,
        actual,
    )
    assert native["response_length/mean"] in (
        sum(responses) / 1024,
        float(format(sum(responses) / 1024, ".6g")),
    )
    assert native["response_length/min"] == min(responses) and native[
        "response_length/max"
    ] == max(responses)
    for rows in pack.values():
        assert len({r["real_bins"] + r["dummy_bins"] for r in rows}) == 1
        assert sum(r["rows"] for r in rows) == 1024
    a, b, c = torch.cat(inputs, dim=1)
    assert a.numel() == sum(responses)
    pairs = {
        "rollout_vs_update": equal_stats(a, c),
        "rollout_vs_old": equal_stats(a, b),
        "old_vs_update": equal_stats(b, c),
    }
    exact = all(
        p[key] == 0
        for p in pairs.values()
        for key in [
            "nonzero",
            "bitwise_nonzero",
            "k1",
            "k3_raw",
            "k3_native_formula",
            "abs_mean",
            "abs_max",
            "clipped",
        ]
    )
    native_zero = all(
        native[k] == 0
        for k in ("mismatch/k3_kl", "rollout_corr/kl", "mismatch/abs_diff")
    )
    result = dict(
        run=root.name,
        step=step,
        rows=1024,
        prompt_groups=128,
        unique_prompts=len(prompts),
        prompt_digest=hashlib.sha256(
            json.dumps(sorted(prompts.items())).encode()
        ).hexdigest(),
        batch_digest=hashlib.sha256(
            json.dumps(sorted(row_hashes)).encode()
        ).hexdigest(),
        input_tokens=actual - len(a),
        total_tokens=actual,
        valid=len(a),
        shortest=min(responses),
        longest=max(responses),
        mean_response=sum(responses) / 1024,
        changed_lora_B=changes,
        rank_digests=files,
        temperature=1.0,
        synced_params=15720,
        replicas=2,
        packing=pack,
        first_mismatches=sorted(first)[:8],
        exact_rows=1024 - len(first),
        native=native,
        exact=exact and native_zero,
        **pairs,
    )
    print(
        "REVIEW", step, result["exact"], pairs["rollout_vs_update"], native, flush=True
    )
    print(
        "PACK",
        [
            (
                name,
                sum(r["real_bins"] for r in rec),
                sum(r["multi_bins"] for r in rec),
                max(r["max_rows"] for r in rec),
            )
            for name, rec in pack.items()
        ],
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("step", type=int)
    args = p.parse_args()
    out = args.run / f"checked-{args.step}.json"
    assert not out.exists()
    record = review(args.run, args.step)
    with out.with_suffix(".tmp").open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
    os.replace(out.with_suffix(".tmp"), out)
