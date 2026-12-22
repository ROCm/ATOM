# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Kept as close as possible to the pinned script that produced the report (black formatting and the
# changes its docstring lists only), so these lint rules are not applied.
# ruff: noqa: C408, FURB122, I001, UP031
"""D22 R3 read-out (stdlib only, deterministic, read-only on its inputs): per-step training-rollout reward of the Miles R3 run.

Source: the driver's `rows` events (one per step, 128 samples, field `raw` = the reward Miles' scorer gave each sample; with
--rm-type math it is 0 / 1), in <run dir>/receipts/<node>/events-*.jsonl (../data/d22/r3_miles/<run> keeps the rows and
ready events only, with the per-sample fields prompt / response / raw / removed).
Cross-check (optional third argument): the Miles train.log lines `log_utils.py:N - rollout K: ... rollout/raw_reward ...`;
every step present in both must agree to 1e-9 (the train.log is not in this kit).

Writes into <out dir> (new files, never overwritten):
  r3_steps.json / r3_steps.csv  one row per step: step (1-based), miles_k (= step-1, compare.py's k), n, n_correct,
                                raw_reward (= accuracy, mean of 0/1), trainlog_raw_reward, prompt / response token sums,
                                response mean, clip ratio (response >= 2048), removed, weight version;
  r3_as_atomrl.log              one `atomrl.trainer.callbacks: step=<k> reward/accuracy=<x> ...` line per step, so the pinned
                                compare.py reads R3 as --a1 / --a2 without being changed (A_k = step k+1, as for R1);
  r3_as_miles_readings.json     R3 in the readings format compare.py takes as --miles (k = 0..80, snapped = R3 accuracy,
                                steps R3 did not reach marked censored), so `compare.py --miles r3_as_miles_readings.json
                                --a1 R1 --a2 R2` pairs R1 against R3 (G0-G3 with M = R3). verdict PASS = extraction
                                consistent; png_sha256 carries the rows-file sha256.
Same as the pinned original (sha256 d5c01c18...) except that the metadata records file names instead of full paths.
Prints `EXTRACT ok steps=n/81 trainlog_matched=m g2=formal|partial(late_window=x/21,not_formal)|none(...) ...`: g2 says whether
compare.py's G2 late window (k 60..80 = steps 61..81) is complete (formal), partial (61..80 steps: compare.py still prints G2,
but it is not the pre-registered G2, report the numbers only) or empty (< 61 steps: compare.py's G2 raises ZeroDivisionError).
Usage: extract_r3.py <run dir> <out dir> [trainlog_raw_reward.txt] [--pm1]
  --pm1: accept +-1 rewards (only for the dry run on L4's reward_f1 data; accuracy = share of +1).
"""

import csv, hashlib, json, re, sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PM1 = "--pm1" in sys.argv
st, out = Path(args[0]), Path(args[1])
tl = Path(args[2]) if len(args) > 2 else None
NSTEP = 81
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

hits = []
files = sorted(st.glob("receipts/*/events-*.jsonl"))
for fn in files:
    for ln, x in enumerate(fn.read_text().splitlines(), 1):
        if '"stage":"rows"' in x and x.endswith("}"):
            hits.append((fn, ln, json.loads(x)))
assert hits, "no rows events under %s/receipts" % st
assert len({h[0] for h in hits}) == 1, "rows events in more than one file"
src = hits[0][0]
steps = {}
for _, ln, e in hits:
    k = e["step"]
    assert k not in steps, ("duplicate rows event", k)
    s = e["samples"]
    raws = [v["raw"] for v in s]
    if PM1:
        assert set(raws) <= {1.0, -1.0}, set(raws)
        corr = raws.count(1.0)
    else:
        assert set(raws) <= {0.0, 1.0}, (
            "rewards are not 0/1 (Miles --rm-type math)",
            sorted(set(raws))[:5],
        )
        corr = int(sum(raws))
    resp = [v["response"] for v in s]
    steps[k] = dict(
        step=k + 1,
        miles_k=k,
        file_line=ln,
        n=len(s),
        n_correct=corr,
        raw_reward=corr / len(s),
        raw_mean=sum(raws) / len(raws),
        prompt_tokens=sum(v["prompt"] for v in s),
        response_tokens=sum(resp),
        response_mean=sum(resp) / len(resp),
        clip_ratio=sum(r >= 2048 for r in resp) / len(resp),
        removed=sum(bool(v["removed"]) for v in s),
        version=e.get("version"),
    )
ks = sorted(steps)
assert ks == list(range(len(ks))), ("steps not contiguous from 0", ks[:5], ks[-5:])
tlv = {}
if tl is not None:
    pat = re.compile(
        r"rollout (\d+): .*?rollout/raw_reward['\"]?\s*[:=]\s*(?:np\.float\d*\()?([-+0-9.eE]+)"
    )
    for line in tl.read_text(errors="replace").splitlines():
        m = pat.search(line)
        if m:
            k, v = int(m.group(1)), float(m.group(2))
            assert tlv.get(k, v) == v, ("conflicting train.log raw_reward", k)
            tlv[k] = v
    for k in ks:
        if k in tlv:
            assert abs(tlv[k] - steps[k]["raw_mean"]) < 1e-9, (
                "rows event vs train.log raw_reward",
                k + 1,
                tlv[k],
                steps[k]["raw_mean"],
            )
for k in ks:
    steps[k]["trainlog_raw_reward"] = tlv.get(k)
rows = [steps[k] for k in ks]
meta = {
    "source_rows_file": src.name,
    "source_sha256": sha(src),
    "trainlog_file": tl.name if tl else None,
    "trainlog_sha256": sha(tl) if tl else None,
    "steps_present": len(rows),
    "steps_expected": NSTEP,
    "trainlog_steps_matched": sum(1 for k in ks if k in tlv),
    "reward_scale": "+-1 (dry run)" if PM1 else "0/1",
}
out.mkdir(parents=True, exist_ok=True)
with open(out / "r3_steps.json", "x") as f:
    json.dump({"meta": meta, "steps": rows}, f, indent=1)
cols = [
    "step",
    "miles_k",
    "n",
    "n_correct",
    "raw_reward",
    "trainlog_raw_reward",
    "prompt_tokens",
    "response_tokens",
    "response_mean",
    "clip_ratio",
    "removed",
    "version",
    "file_line",
]
with open(out / "r3_steps.csv", "x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
with open(out / "r3_as_atomrl.log", "x") as f:
    f.write(
        "# D22 R3 (Miles) per-step values in AtomRL callback-line form for compare.py; source %s sha256 %s\n"
        % (src.name, meta["source_sha256"])
    )
    for r in rows:
        f.write(
            "R3 atomrl.trainer.callbacks: step=%d reward/accuracy=%.10g reward/mean=%.10g prompt_length/mean=%.10g "
            "response_length/mean=%.10g response_length/clip_ratio=%.10g\n"
            % (
                r["step"],
                r["raw_reward"],
                r["raw_mean"],
                r["prompt_tokens"] / r["n"],
                r["response_mean"],
                r["clip_ratio"],
            )
        )
rd = {
    "verdict": "PASS",
    "note": "D22 R3 Miles run as the M series for compare.py (not a plot reading); PASS = rows events "
    "consistent with train.log; steps not reached are censored",
    "png_sha256": "R3rows-" + meta["source_sha256"],
    "censored_k": [k for k in range(NSTEP) if k not in steps],
    "meta": meta,
    "steps": [
        {
            "k": k,
            "snapped": steps[k]["raw_reward"] if k in steps else None,
            "censored": k not in steps,
        }
        for k in range(NSTEP)
    ],
}
with open(out / "r3_as_miles_readings.json", "x") as f:
    json.dump(rd, f, indent=1)
first, last = rows[:5], rows[-5:]
# G2 needs compare.py's late window k = 60..80 (steps 61..81) complete. < 61 steps -> compare.py's G2
# raises ZeroDivisionError (empty window; use --early); 61..80 steps -> compare.py prints G2 on a partial window, not a formal G2.
nl = sum(1 for r in rows if r["miles_k"] >= 60)
g2 = (
    "formal"
    if nl == 21
    else (
        "partial(late_window=%d/21,not_formal)" % nl
        if nl
        else "none(<61_steps,ZeroDivisionError,use_--early)"
    )
)
print(
    "EXTRACT ok steps=%d/%d trainlog_matched=%d g2=%s mean(first5)=%.4f mean(last5)=%.4f source=%s"
    % (
        len(rows),
        NSTEP,
        meta["trainlog_steps_matched"],
        g2,
        sum(r["raw_reward"] for r in first) / len(first),
        sum(r["raw_reward"] for r in last) / len(last),
        src.name,
    )
)
