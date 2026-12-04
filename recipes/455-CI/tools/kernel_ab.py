#!/usr/bin/env python3
"""Shape lists and comparison for kernel_ab.sh (455-CI guide §3.7).

kernel_ab.py shapes <aiter root> <model regex> <out dir>
    <out>/shapes_<family>.csv: the model's gfx1250 / cu_num 256 shapes in each family
    below, from its model_configs files; <out>/families.txt: "<family> <tuner command>"
    per family with shapes. Prints the model's other tuned files: not covered here.
kernel_ab.py compare <old log> <new log> [<old repeat log>]
    new / old per shape from two `--run_config` logs, the noise from a repeat of the
    old image, a summary per (N, K) and the shapes that moved most.
"""

import collections
import csv
import glob
import math
import os
import re
import statistics
import sys

# family: (untuned CSV in aiter/configs, tuner command; --run_config with no CSV = serving's lookup)
FAMILIES = {
    "a8w8_blockscale_mxscale_bpreshuffle": (
        "a8w8_blockscale_mxscale_bpreshuffle_untuned_gemm",
        "csrc/gemm_a8w8_mxfp8_bpreshuffle/gemm_a8w8_mxfp8_bpreshuffle_tune.py --mxscale_table",
    ),
    "bf16": ("bf16_untuned_gemm", "gradlib/gradlib/gemm_tuner.py"),
}
ROW = re.compile(r"^\((\d+), (\d+), (\d+), ([^)]*)\)\s+\|\s+([\d.]+|N/A)\s+\|\s+(\S+)")


def shapes(root, regex, out):
    cfg = os.path.join(root, "aiter", "configs")
    rx = re.compile(regex)
    lines = []
    for fam, (untuned, tuner) in FAMILIES.items():
        with open(os.path.join(cfg, f"{untuned}.csv"), newline="") as f:
            keys = next(csv.reader(f))
        tuned = "tuned".join(untuned.rsplit("untuned", 1))
        seen, rows = set(), []
        for p in sorted(glob.glob(os.path.join(cfg, "model_configs", "*.csv"))):
            b = os.path.basename(p)
            if not rx.search(b) or (tuned not in b and untuned not in b):
                continue
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("gfx", "gfx1250") not in ("", "gfx1250") or r.get(
                        "cu_num", "256"
                    ) not in ("", "256"):
                        continue
                    k = tuple(r.get(c, "") for c in keys)
                    if k not in seen:
                        seen.add(k)
                        rows.append(k)
        if rows:
            with open(os.path.join(out, f"shapes_{fam}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(keys)
                w.writerows(rows)
            lines.append(f"{fam} {tuner}")
        print(f"{fam}: {len(rows)} shapes")
    with open(os.path.join(out, "families.txt"), "w") as f:
        f.write("".join(x + "\n" for x in lines))
    # the model's other tuned tables (other GEMM families, grouped MoE): not covered here
    covered = ["tuned".join(u.rsplit("untuned", 1)) for u, _ in FAMILIES.values()]
    for p in sorted(glob.glob(os.path.join(cfg, "model_configs", "*.csv"))):
        b = os.path.basename(p)
        if (
            not rx.search(b)
            or "untuned" in b
            or "tuned" not in b
            or any(c in b for c in covered)
        ):
            continue
        with open(p, newline="") as f:
            n = sum(
                r.get("gfx") == "gfx1250" and r.get("cu_num") == "256"
                for r in csv.DictReader(f)
            )
        if n:
            print(f"not covered: {b} ({n} gfx1250 rows)")


def load(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = ROW.match(line)
            if m and m.group(5) != "N/A" and m.group(6) == "OK":
                out[(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))] = (
                    float(m.group(5))
                )
    return out


# MI455X dense peaks, FLOP/s (the PEAK table of LLM-Booster #738's breakdown script)
PEAK = {"bf16": 5033e12, "fp8": 20133e12}


def flops_floor_us(shape):
    """The shortest time a GEMM of this shape can take at the dense peak, in us."""
    m, n, k, rest = shape
    return 2 * m * n * k / PEAK["bf16" if "bfloat16" in rest else "fp8"] * 1e6


def spread(xs):
    """p5 / p50 / p95; statistics.quantiles needs two values on Python <= 3.12."""
    if len(xs) < 2:
        return f"p50 {statistics.median(xs):.3f}" if xs else "no shapes"
    q = statistics.quantiles(xs, n=20)
    return f"p5 {q[0]:.3f} p50 {statistics.median(xs):.3f} p95 {q[-1]:.3f}"


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def compare(old_log, new_log, rep_log=None):
    old, new = load(old_log), load(new_log)
    rep = load(rep_log) if rep_log else {}
    common = sorted(set(old) & set(new))
    print(f"shapes: old {len(old)} OK, new {len(new)} OK, both {len(common)}")
    for tag, path in (("old", old_log), ("new", new_log)):
        with open(path, errors="replace") as f:
            n = sum(
                1 for x in f if (m := ROW.match(x)) and m[5] == "N/A" and m[6] == "OK"
            )
        if n:  # the tuner's run_perftest captured no kernel for them
            print(f"{tag}: {n} shapes passed the check but have no latency (N/A)")
    if not common:
        return
    r = {s: new[s] / old[s] for s in common}
    # A tuner's run_perftest can miss kernels (aiter main 12-02: 20 us for M16384 N67584
    # K7168). A time below what the dense peak allows is not a measurement.
    suspect = sorted(s for s in r if min(old[s], new[s]) < flops_floor_us(s))
    if suspect:
        print(
            f"faster than the peak allows, left out: {len(suspect)}, e.g. {suspect[:3]}"
        )
        r = {s: v for s, v in r.items() if s not in suspect}
        common = sorted(r)
    if not r:
        return
    if rep:
        noise = [rep[s] / old[s] for s in common if s in rep]
        print(f"noise (old repeat / old): {len(noise)} shapes, {spread(noise)}")
    print(
        f"new / old: geomean {gmean(r.values()):.3f}, {spread(list(r.values()))}; "
        f"faster > 5%: {sum(v < 0.95 for v in r.values())}, slower > 5%: {sum(v > 1.05 for v in r.values())}"
    )
    print(
        f"\n{'N':>7} {'K':>6} {'shapes':>6} {'geomean new/old':>16} {'min':>6} {'max':>6} {'old sum us':>11} {'new sum us':>11}"
    )
    by = collections.defaultdict(list)
    for s in common:
        by[(s[1], s[2])].append(s)
    for (n, k), ss in sorted(by.items(), key=lambda x: gmean([r[s] for s in x[1]])):
        v = [r[s] for s in ss]
        print(
            f"{n:>7} {k:>6} {len(ss):>6} {gmean(v):>16.3f} {min(v):>6.2f} {max(v):>6.2f} "
            f"{sum(old[s] for s in ss):>11.1f} {sum(new[s] for s in ss):>11.1f}"
        )
    print("\nlargest moves (M, N, K, rest: old us -> new us):")
    for s in sorted(common, key=lambda s: -abs(math.log(r[s])))[:15]:
        print(f"  {s}: {old[s]:.2f} -> {new[s]:.2f} ({r[s]:.2f}x)")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "shapes":
        shapes(*sys.argv[2:])
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        sys.exit(__doc__)
