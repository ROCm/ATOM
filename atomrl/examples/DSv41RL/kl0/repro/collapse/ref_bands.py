# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reference bands of the mechanism arms (report only; new, reads kl0/repro/data/collapse through rep_tm.py's load / ent /
wmean): measured entropy mean of steps 61-70 of the T runs (T1, T2: the T arm, the arms' base) and of the five KL=0
100-step runs (k100-1..5), their means (rep_tm.py's T_MEAN / K_MEAN constants) and the step-70 validation means the arms'
VAL lines compare with (rep_tm.py's VAL70_K / VAL70_T).
Usage: python3 -I ref_bands.py"""

import importlib.util
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True
C = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rep_tm", C / "rep_tm.py")
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)


def main():
    rows = {}
    for group, names in (
        ("T", ("T1", "T2")),
        ("k100", tuple(f"k100-{n}" for n in range(1, 6))),
    ):
        es = []
        for n in names:
            e = tm.wmean(tm.ent(tm.load(tm.D / f"{n}.log")), 61, 70, full=True)
            es.append(e)
            print(f"E61-70 {n} {e:.4f}")
        rows[group] = es
        print(
            f"BAND {group} E61-70 {min(es):.4f}-{max(es):.4f} mean={st.mean(es):.4f} n={len(es)}"
        )
    print(
        f"CONST rep_tm T_MEAN={tm.T_MEAN} K_MEAN={tm.K_MEAN} (pre-registered from the rounded E61-70 values; "
        f"recomputed here {st.mean(rows['T']):.4f} / {st.mean(rows['k100']):.4f})"
    )
    print(f"VAL70 k100 mean={tm.VAL70_K:.4f} T mean={tm.VAL70_T:.4f}")


if __name__ == "__main__":
    main()
