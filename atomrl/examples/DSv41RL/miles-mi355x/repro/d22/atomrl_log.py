# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step time and validation accuracy of the AtomRL D22 runs from their trainer logs.

Step time = median of perf/time_per_step (the trainer's step timer) over steps 2-81 (step 1 carries the
warm-up); also printed: steps 2-80 and the wall between adjacent callback lines.
Validation = the '[eval] step=N acc=...' lines (236 problems x 4 samples at steps 0, 40, 80).

Usage: python3 -I atomrl_log.py LOG [LOG ...]
"""

import datetime as dt
import re
import statistics as st
import sys
from pathlib import Path

for p in sys.argv[1:]:
    A, ts, ev = {}, {}, []
    for ln in Path(p).read_text(errors="replace").splitlines():
        if "[eval] step=" in ln and " acc=" in ln:
            m = re.search(r"\[eval\] step=(\d+) acc=([0-9.]+)", ln)
            ev.append((int(m.group(1)), float(m.group(2))))
        if "trainer.callbacks: step=" not in ln:
            continue
        kv = dict(re.findall(r"(\S+?)=([-\d.eE]+)(?=\s|$)", ln))
        s = int(kv["step"])
        A[s] = {k: float(v) for k, v in kv.items() if k != "step"}
        ts[s] = dt.datetime.strptime(ln[:19], "%Y-%m-%d %H:%M:%S")
    n = max(A)
    t = [A[s]["perf/time_per_step"] for s in range(2, n + 1)]
    t80 = [A[s]["perf/time_per_step"] for s in range(2, min(n, 80) + 1)]
    wall = [(ts[s] - ts[s - 1]).total_seconds() for s in range(2, n + 1)]
    print(f"{p.split('/')[-1]}: {n} steps")
    print(
        f"  perf/time_per_step median steps 2-{n}: {st.median(t):.3f} s (steps 2-80: {st.median(t80):.3f} s)"
    )
    print(f"  wall between callback lines, median steps 2-{n}: {st.median(wall):.1f} s")
    print(
        "  validation accuracy: " + ", ".join(f"step {s} {100 * a:.1f}%" for s, a in ev)
    )
