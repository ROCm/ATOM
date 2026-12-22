# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Measured-entropy calibration of the F arm's uninterrupted control FPLAIN1 (ratio pinned to 1, steps 0-100 in one run): F
logs no entropy, so its steps 91-100 are read through cmpc.py's proxy; this resumes FPLAIN1's step-100 checkpoint for two
steps with the standard config (which logs entropy) and corrects the proxy by the measured bias. Report and verdict
(stdlib only, read-only), fixed before the calibration run's numbers existed and unchanged in logic: a copy of cal_f2.py
with the source switched from F2 to FPLAIN1 and one check added (PCHK: P must equal the 0.271817 of rep_tm.py's CLASS line
for FPLAIN1). Uses cmpc.py only through import (parse() and the proxy constants PA, PB); its sha is printed next to the
value pinned here.
  python3 -I cal_fplain.py <FPLAIN1 log (data/collapse/FPLAIN1.log)> <calibration log (data/collapse/FPLAIN1-cal.log)>
Lines:
  REP    cmpc.py sha vs pin, PA / PB
  FPLAIN proxy mean 91-100 (P_fp), proxy slope 81-100, k3 median 91-100, proxy at 100 (the F rule, as rep_tf.classify_f_proxy)
  PCHK   P_fp at 6 decimals vs 0.271817 (rep_tm.py's CLASS line for FPLAIN1); a mismatch makes the verdict UNREADABLE
  CAL    per cal step s > 100: measured actor/entropy, frac, proxy(cal), resid = measured - proxy(cal); B = mean resid over
         101..102 (the "formula bias", computed as summn2.py does for F1-cal); E_cal = P_fp + B; E_cal(101 only); E101 direct;
         reference E101 - P_fp (contains the trend); validity items
  CAL_TREND  E_trend = E101 + |proxy slope 81-100| x 5.5 (E101 moved back to the window centre 95.5 along the proxy trend):
         REPORT ONLY, no class from it (READ §1 table, §4); says so when it and E_cal fall on opposite sides of 0.26
  VERDICT  COLLAPSE_100 | PARTIAL_100 | NO_COLLAPSE_100 (+ calibrated / inferred) | UNREADABLE(<why>)
"""

import hashlib
import importlib.util
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMPC = HERE / "cmpc.py"
spec = importlib.util.spec_from_file_location("cmpc", CMPC)
cmpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmpc)

LINE_COL, LINE_NO, BAND = (
    0.26,
    0.33,
    0.03,
)  # collapse / no-collapse lines of the F rule; within ±0.03 of a line -> "inferred"
K3_COL, K3_NO, SLOPE_NO = 0.1, 0.05, -0.0025
CAL_STEPS = (101, 102)
P_TM = 0.271817  # rep_tm.py report data/collapse/FPLAIN1.log fplain FPLAIN1: CLASS FPLAIN1 PARTIAL_100 proxyE91-100=0.271817
FR, EN, K3 = "mismatch/frac_abs_gt_0.1", "actor/entropy", "mismatch/k3_kl"


CMPC_SHA = "443bfa4f1919ecfeab57138b56b05d813652d413c60aba03aebcddd860ead972"  # this repository's cmpc.py (the pinned judge with paths / comments adapted, then black and lint fixes)


def pinned_sha():
    return CMPC_SHA


def f4(x):
    return "-" if x is None else f"{x:.4f}"


def val(d, s, k):
    return d["steps"].get(s, {}).get(k) if d else None


def proxy(f):
    return None if f is None else cmpc.PA + cmpc.PB * f


def slope(pts):
    pts = [(s, v) for s, v in pts if v is not None]
    if len(pts) < 3:
        return None
    mx, my = st.mean([s for s, _ in pts]), st.mean([v for _, v in pts])
    den = sum((s - mx) ** 2 for s, _ in pts)
    return sum((s - mx) * (v - my) for s, v in pts) / den if den else None


def classify(E, sl, k3):
    if E <= LINE_COL and k3 >= K3_COL:
        return "COLLAPSE_100"
    if E >= LINE_NO and sl is not None and sl > SLOPE_NO and k3 < K3_NO:
        return "NO_COLLAPSE_100"
    return "PARTIAL_100"


def main(fy, fc):
    sha = hashlib.sha256(CMPC.read_bytes()).hexdigest()
    pin = pinned_sha()
    print(
        f"REP cmpc.py sha256={sha[:16]} pinned={str(pin)[:16]} {'match' if sha == pin else 'MISMATCH'}; PA={cmpc.PA:.6f} PB={cmpc.PB:.6f}"
    )
    why = []
    Y = cmpc.parse(Path(fy).read_text()) if Path(fy).is_file() else None
    raw = Path(fc).read_text() if Path(fc).is_file() else ""
    C = cmpc.parse(raw) if raw else None
    py = sl = k3m = None
    if Y:
        pr = [proxy(val(Y, s, FR)) for s in range(91, 101)]
        k3 = [val(Y, s, K3) for s in range(91, 101)]
        if any(a is None for a in pr) or any(a is None for a in k3):
            why.append("FPLAIN steps 91-100 incomplete")
        else:
            py, k3m = st.mean(pr), st.median(k3)
        sl = slope([(s, proxy(val(Y, s, FR))) for s in range(81, 101)])
        print(
            f"FPLAIN P_proxy91-100={f4(py)} slope81-100={f4(sl)} k3med91-100={f4(k3m)} proxy100={f4(proxy(val(Y, 100, FR)))} "
            f"segments={[s['name'] + ' ' + s['exit'] for s in Y['segs']]}"
        )
        pchk = py is not None and f"{py:.6f}" == f"{P_TM:.6f}"
        print(
            f"PCHK P_proxy91-100={'-' if py is None else f'{py:.6f}'} vs rep_tm FPLAIN1 {P_TM:.6f} {'match' if pchk else 'MISMATCH'}"
        )
        if not pchk:
            why.append(f"P_fp != {P_TM:.6f} of rep_tm FPLAIN1")
    else:
        why.append("FPLAIN log missing")
        print(f"FPLAIN none ({fy} missing)")
    B = B1 = e101 = None
    if C:
        ks = sorted(C["steps"])
        res = {}
        parts = []
        for s in ks:
            e, f = val(C, s, EN), val(C, s, FR)
            r = None if e is None or f is None else e - proxy(f)
            if s in CAL_STEPS and r is not None:
                res[s] = r
            parts.append(
                f"s{s}: entropy={f4(e)} frac={f4(f)} proxy={f4(proxy(f))} resid={f4(r)}"
            )
        e101 = val(C, 101, EN)
        resume = next(
            (ln for ln in raw.splitlines() if "Ray resume complete" in ln), ""
        )
        lr = val(C, 101, "actor/lr")
        cf, kl = val(C, 101, "pg_clipfrac"), val(C, 101, "actor/ppo_kl")
        s100cfg = (cf is not None and cf > 0) or (kl is not None and kl != 0)
        if not ks or ks[0] != 101:
            why.append(f"first cal step {ks[0] if ks else 'none'} != 101")
        if "global_step=101" not in resume:
            why.append("no 'Ray resume complete ... global_step=101'")
        if 101 not in res:
            why.append("step 101 lacks actor/entropy or the mismatch frac")
        if lr is None or abs(lr - 3e-5) > 1e-12:
            why.append(f"lr at 101 = {lr}")
        if not s100cfg:
            why.append(
                "step 101 pg_clipfrac = ppo_kl = 0 (F switch on, not the s100 config)"
            )
        if res:
            B = st.mean(res.values())
            B1 = res.get(101)
        print(
            "CAL steps="
            + ",".join(map(str, ks))
            + " | "
            + " | ".join(parts)
            + f" | B(101-102)={f4(B)} n={len(res)} B(101)={f4(B1)} E101_direct={f4(e101)}"
            f" E_cal=P_fp+B={f4(None if py is None or B is None else py + B)} E_cal(101 only)={f4(None if py is None or B1 is None else py + B1)}"
            f" ref:E101-P_fp={f4(None if py is None or e101 is None else e101 - py)} (contains the 91-100 -> 101 trend)"
            f" | lr101={lr} pg_clipfrac101={cf} ppo_kl101={kl} resume=[{resume.strip()[-80:]}]"
            f" segments={[s['name'] + ' ' + s['exit'] for s in C['segs']]} tracebacks={C['tb']}"
        )
    else:
        why.append("calibration log missing or empty")
        print(f"CAL none ({fc} missing or empty: not run or not fetched)")
    if why or py is None or B is None:
        print(
            f"VERDICT UNREADABLE({'; '.join(why) or 'no number'}) -> FPLAIN1 stays PARTIAL_100 (uncalibrated proxy)"
        )
        return
    E = py + B
    et = None if e101 is None or sl is None else e101 + abs(sl) * 5.5
    side = (
        "-"
        if et is None
        else (
            "same side of 0.26 as E_cal"
            if (et <= LINE_COL) == (E <= LINE_COL)
            else "OPPOSITE side of 0.26 from E_cal (report only)"
        )
    )
    print(
        f"CAL_TREND E_trend=E101+|slope81-100|*5.5={f4(et)} (|slope|={f4(None if sl is None else abs(sl))}) {side}; report only, no class (READ §1, §4)"
    )
    cls = classify(E, sl, k3m)
    near = (
        abs(E - LINE_COL) <= BAND or abs(E - LINE_NO) <= BAND
    )  # PLAN §5: within ±0.03 of either line -> inferred
    tag = "inferred" if near else "calibrated"
    extra = ""
    if (
        B1 is not None
        and len([s for s in CAL_STEPS if s in C["steps"]]) > 1
        and classify(py + B1, sl, k3m) != cls
    ):
        tag, extra = (
            "inferred",
            f"; step-101-only E_cal {f4(py + B1)} gives {classify(py + B1, sl, k3m)}",
        )
    print(
        f"VERDICT {cls} ({tag}) E_cal={f4(E)} line={LINE_COL} margin={f4(E - LINE_COL)} k3med={f4(k3m)} n_cal={len([s for s in CAL_STEPS if s in C['steps']])}{extra}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
