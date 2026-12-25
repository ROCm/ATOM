# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cross-check immutable audit records. The only score window is steps 2,3,4 of a four-step run."""

import argparse
import json
import statistics
from decimal import Decimal as D
from decimal import getcontext
from pathlib import Path

getcontext().prec = 46
TARGET = D("1057.3878147661558")
FIELDS = ("gen", "old_log_prob", "update_actor", "update_weights")


def through(tokens, sec):
    if not tokens > 0 or not sec > 0:
        raise ValueError("empty duration or token count")
    den = 8 * sec
    return tokens / den, tokens >= TARGET * den


def require(x, msg):
    if not x:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(), parse_float=D)


def timing(ds):
    window = ds[1:]
    require(len(ds) == 4, "four steps required")
    elapsed = [s["native"]["timing_s/step"] for s in window]
    require(all(t > 0 for t in elapsed), "bad duration")
    total = sum(s["total_tokens"] for s in window)
    tps, ok = through(total, sum(elapsed))
    return {
        "total": total,
        "seconds": str(sum(elapsed)),
        "throughput": str(tps),
        "median": str(statistics.median(elapsed)),
        "satisfies_rate": ok,
        "stage": {
            k: statistics.median(s["native"]["timing_s/" + k] for s in window)
            for k in FIELDS
        },
    }


def verify(root, name):
    ref = root / "packref1"
    run = root / name
    require(
        name.startswith("packzero") and name[8:].isdigit(), "unexpected candidate type"
    )
    validated = read(run / "validated.json")
    base = read(ref / "validated.json")
    split = read(run / "split.json")
    paired = read(run / "paired.json")
    for p in (ref, run):
        require(
            (p / "exit").read_text().strip() == "exit=0",
            "run did not exit successfully",
        )
    for tag, v in (("packref1", base), (name, validated)):
        require(
            v["run"] == tag
            and v["steps"] == 4
            and v["rows"] == 4096
            and v["exit"] == 0
            and len(v["independent"]) == 4,
            tag,
        )
    require(validated["exact"] and paired["all_exact"], "nonzero KL")
    require(
        paired["measured_steps"] == [2, 3, 4]
        and paired["baseline"] == "packref1"
        and paired["trial"] == name,
        "mismatched comparator",
    )
    require(
        len(split) == 4 and len(paired["paired_prompt_digests"]) == 4,
        "missing step data",
    )
    aa = []
    bb = []
    for j in range(4):
        i = j + 1
        a, b = [read(folder / f"checked-{i}.json") for folder in (ref, run)]
        aa.append(a)
        bb.append(b)
        row = validated["independent"][j]
        require(
            a["step"] == b["step"] == row["step"] == split[j]["step"] == i,
            "misaligned step",
        )
        require(
            a["rows"] == b["rows"] == b["exact_rows"] == 1024
            and a["prompt_groups"] == b["prompt_groups"] == 128,
            "not 128x8",
        )
        require(
            a["prompt_digest"]
            == b["prompt_digest"]
            == paired["paired_prompt_digests"][j],
            "unpaired prompts",
        )
        require(
            a["temperature"] == b["temperature"] == 1
            and a["input_tokens"] == b["input_tokens"],
            "temperature or prompt size",
        )
        require(
            b["valid"] == row["valid"] > 0
            and b["shortest"] > 0
            and b["longest"] <= 2048,
            "empty or excessive generation",
        )
        require(
            a["total_tokens"] == a["input_tokens"] + a["valid"]
            and b["total_tokens"] == b["input_tokens"] + b["valid"],
            "wrong token count",
        )
        require(
            len(b["rank_digests"]) == len(set(b["rank_digests"])) == 8
            and len(b["changed_lora_B"]) == 8
            and min(b["changed_lora_B"]) > 0,
            "rank or LoRA",
        )
        require(
            b["synced_params"] == 15720
            and b["replicas"] == 2
            and b["native"]["actor/grad_norm"] > 0,
            "missing update",
        )
        require(
            b["native"]["mismatch/k3_kl"]
            == b["native"]["mismatch/abs_diff"]
            == b["native"]["rollout_corr/kl"]
            == 0,
            "native KL",
        )
        require(
            split[j]["admitted"] == 1024
            and not split[j]["cross_prefill_lengths"]
            and split[j]["affected_rows"] == 0,
            "prefill",
        )
        for k in ("rollout_vs_update", "rollout_vs_old", "old_vs_update"):
            v = b[k]
            require(
                v["valid"] == b["valid"]
                and v["dtypes"] == ["torch.float32"] * 2
                and row["mismatches"][k] == 0,
                "untested rows",
            )
            require(
                all(
                    v[key] == 0
                    for key in (
                        "k1",
                        "k3_raw",
                        "k3_native_formula",
                        "clipped",
                        "bitwise_nonzero",
                        "nonzero",
                        "abs_mean",
                        "abs_max",
                    )
                ),
                k,
            )
        for k, m in [("old", 20480), ("update", 10240)]:
            r = row["packs"][k]
            require(
                r["actual"] == b["total_tokens"]
                and r["budget"] == m
                and r["multi"] > 0
                and sum(t["rows"] for t in b["packing"][k]) == 1024,
                k,
            )
    require(
        validated["valid"] == sum(b["valid"] for b in bb)
        and len({b["batch_digest"] for b in bb}) == 4,
        "repeated input or missing tokens",
    )
    x, y = timing(aa), timing(bb)
    require(
        float(x["median"]) == 216.657 and paired["base"]["total_tps_per_gpu"] == TARGET,
        "reference changed",
    )
    for z, k, ds in ((x, "base", aa), (y, "actual", bb)):
        original = z["total"] / (
            8 * sum(float(d["native"]["timing_s/step"]) for d in ds[1:])
        )
        require(
            original == float(paired[k]["total_tps_per_gpu"])
            and D(z["median"]) == paired[k]["median_s"],
            "inconsistent audit timing",
        )
    return {
        "run": name,
        "valid": validated["valid"],
        "rows": 4096,
        "fp32_errors": 0,
        "native_k3": [0] * 4,
        "measured_steps": [2, 3, 4],
        "target": str(TARGET),
        "measured": y,
        "reference": x,
        "ratio": str(D(y["throughput"]) / TARGET),
        "pass_parity": y["satisfies_rate"],
        "gap_s": D(y["median"]) - D(x["median"]),
        "stage_gaps_s": {k: y["stage"][k] - x["stage"][k] for k in FIELDS},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("candidate")
    a = p.parse_args()
    # Threshold comparisons never use the rounded percentages or a numerical tolerance.
    require(not through(8 * (TARGET - D("0.0000000000001")), D(1))[1], "round-up")
    require(through(8 * TARGET, D(1))[1], "equality")
    print(json.dumps(verify(a.root, a.candidate), indent=2, default=str))
