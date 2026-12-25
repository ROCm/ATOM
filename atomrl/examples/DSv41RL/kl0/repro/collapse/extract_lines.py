# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reduce a run's train.log (or a '## SEGMENT'-headed concatenation of segments) to the lines the collapse judges
(cmpc.py, summn2.py, rep_tf.py, rep_tf3.py, cal_f2.py) read: segment headers (renamed), callbacks lines cut to the keys
below, [eval] result lines, the trainer's 'response positions are exactly 0.0' lines, 'Ray resume complete' lines and
Traceback / ERROR lines; the timestamp / level prefix is dropped.
  python3 -I extract_lines.py [--key <callbacks key>]... [--trace] <log> <segment name> [<segment name> ...] > <name>.log
Each '## SEGMENT' header of the input, in order, is renamed to the next name given (one name and no header: one is added).
--key adds a callbacks key after the default ones (the uninterrupted controls keep timing_s/gen for rep_tm.py's TIME
line); --trace keeps the '## TRACE <segment> <n> files' lines (renamed like the segment headers) that rep_tm.py prints.
"""

import re
import sys

KEYS = (
    "step",
    "actor/entropy",
    "actor/grad_norm",
    "actor/lr",
    "actor/ppo_kl",
    "pg_clipfrac",
    "mismatch/frac_abs_gt_0.1",
    "mismatch/k3_kl",
    "prompt_length/mean",
    "prompt_length/max",
    "prompt_length/min",
    "response_length/accuracy_unclipped",
    "reward/accuracy",
    "rollout_corr/rollout_is_mean",
)  # output order
PREFIX = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:[.,]\d+)? \[[A-Z]+\] ")


def main(path, names, extra=(), trace=False):
    names = list(names)
    keys = KEYS + tuple(extra)
    cur = names[0] if names else "?"
    out = []
    # one-shot open, closed as the expression ends (SIM115)
    lines = open(path, errors="replace").read().splitlines()  # noqa: SIM115
    if not any(ln.startswith("## SEGMENT ") for ln in lines):
        out.append(f"## SEGMENT {names.pop(0)} exit=none")
    for ln in lines:
        if ln.startswith("## SEGMENT "):
            p = ln.split()
            cur = names.pop(0)
            out.append(f"## SEGMENT {cur} {p[3] if len(p) > 3 else 'exit=none'}")
            continue
        if trace and ln.startswith("## TRACE "):
            p = ln.split()
            out.append(" ".join(["## TRACE", cur] + p[3:]))
            continue
        s = PREFIX.sub("", ln)
        if "trainer.callbacks: step=" in s:
            head = s[: s.index("step=")]
            kv = dict(t.split("=", 1) for t in s[len(head) :].split() if "=" in t)
            if "actor/entropy" not in kv and "entropy" in kv:
                kv["actor/entropy"] = kv["entropy"]
            out.append(head + " ".join(f"{k}={kv[k]}" for k in keys if k in kv))
        elif "[eval] step=" in s and " acc=" in s:
            out.append(s)
        elif "response positions are exactly 0.0" in s:
            out.append(s[s.index("rollout_log_probs:") :])
        elif "Ray resume complete" in s or "Traceback" in s or "] ERROR" in ln:
            out.append(s)
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a, extra, trace = sys.argv[1:], [], False
    while a and a[0] in ("--key", "--trace"):
        if a[0] == "--trace":
            trace, a = True, a[1:]
        else:
            extra.append(a[1])
            a = a[2:]
    if len(a) < 2:
        sys.exit(__doc__)
    main(a[0], a[1:], extra, trace)
